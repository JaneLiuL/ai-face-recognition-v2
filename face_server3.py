# file: ai_server_final_en.py
import os
import cv2
import numpy as np
import insightface
from flask import Flask, request, jsonify
from insightface.app import FaceAnalysis
import sys
import onnxruntime as ort
import threading
import queue
import time

from liveness_detector3 import LivenessPredictor

app = Flask(__name__)

# --- Core components for asynchronous processing ---
liveness_queue = queue.Queue(maxsize=10)
latest_liveness_result = {"label": "pending", "probability": 0.0}
liveness_lock = threading.Lock()

# --- Global model loading ---
face_app = None
liveness_predictor = None
known_face_embeddings = None
known_face_names = None

def initialize_models():
    global face_app, liveness_predictor, known_face_embeddings, known_face_names
    print("="*60)
    print("Initializing InsightFace face recognition model...")
    
    # 检查可用的执行提供程序
    available_providers = ort.get_available_providers()
    print(f"Available providers: {available_providers}")
    
    # 智能检测GPU并选择最佳执行提供程序
    if 'CUDAExecutionProvider' in available_providers:
        print("🚀 CUDA GPU detected! Using GPU acceleration for optimal performance")
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    else:
        print("⚠️  CUDA GPU not available, using CPU mode")
        print("   Note: Performance will be slower without GPU acceleration")
        providers = ['CPUExecutionProvider']
    
    try:
        face_app = FaceAnalysis(providers=providers)
        face_app.prepare(ctx_id=0, det_size=(640, 640))
        print("✅ InsightFace model initialized successfully.")
    except Exception as e:
        print(f"❌ InsightFace initialization failed: {e}")
        print("   Trying to continue with CPU mode...")
        try:
            face_app = FaceAnalysis(providers=['CPUExecutionProvider'])
            face_app.prepare(ctx_id=0, det_size=(640, 640))
            print("✅ InsightFace model initialized with CPU mode.")
        except Exception as e2:
            print(f"❌ CPU mode also failed: {e2}")
            sys.exit(1)

    try:
        # 根据GPU可用性选择设备
        if 'CUDAExecutionProvider' in available_providers:
            print("🚀 Initializing LivenessPredictor with GPU support...")
            liveness_predictor = LivenessPredictor(device_id=0)  # 0 for GPU
            print("✅ LivenessPredictor initialized with GPU support.")
        else:
            print("⚠️  Initializing LivenessPredictor in CPU mode...")
            liveness_predictor = LivenessPredictor(device_id=-1)  # -1 for CPU
            print("✅ LivenessPredictor initialized with CPU support.")
    except Exception as e:
        print(f"❌ LivenessPredictor initialization failed: {e}")
        print("   Service will run without liveness detection.")
        liveness_predictor = None

    known_face_embeddings = []
    known_face_names = []
    known_faces_dir = "known_faces"
    if os.path.exists(known_faces_dir):
        print("Loading known faces database...")
        for filename in os.listdir(known_faces_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                path = os.path.join(known_faces_dir, filename)
                name = os.path.splitext(filename)[0]
                image = cv2.imread(path)
                if image is None: continue
                faces = face_app.get(image)
                if len(faces) == 1:
                    # Ensure normed_embedding is also used when loading
                    known_face_embeddings.append(faces[0].normed_embedding)
                    known_face_names.append(name)
        print(f"✅ Known faces loaded, total: {len(known_face_names)}.")
    if known_face_embeddings:
        known_face_embeddings = np.array(known_face_embeddings)
    print("="*60)


# --- Background worker thread execution function ---
def liveness_worker():
    print("Liveness detection background worker thread started...")
    while True:
        try:
            img, bbox = liveness_queue.get()
            results = liveness_predictor.predict_batch(img, [bbox])
            if results:
                with liveness_lock:
                    global latest_liveness_result
                    latest_liveness_result = results[0]
            liveness_queue.task_done()
        except Exception as e:
            print(f"Error in liveness detection background thread: {e}")
            time.sleep(1)


# --- Flask API Endpoints ---

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint for Docker"""
    return jsonify({"status": "healthy", "message": "AI Face Recognition service is running"})

@app.route('/recognize', methods=['POST'])
def recognize():
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
    
    file = request.files['file']
    try:
        image_stream = file.read()
        nparr = np.frombuffer(image_stream, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None: return jsonify({"error": "Could not decode image"}), 400

        faces = face_app.get(img)
        if not faces:
            return jsonify({"results": []})

        largest_face = max(faces, key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))

        if not liveness_queue.full():
            liveness_queue.put((img.copy(), largest_face.bbox.astype(int).tolist()))
        else:
            print("Warning: Liveness detection queue is full, skipping current frame.")

        # --- Core Correction Section ---
        
        # 4. Recognize the largest face
        # *** Core fix: Must use .normed_embedding ***
        current_embedding = largest_face.normed_embedding
        
        best_match_score = 0.0
        best_match_name = "Unknown"
        if known_face_embeddings is not None and known_face_embeddings.any():
            # The dot product here is now cosine similarity, in the range [-1, 1]
            similarities = np.dot(known_face_embeddings, current_embedding)
            best_match_index = np.argmax(similarities)
            best_match_score = similarities[best_match_index]
        
        # 5. Read the latest liveness result
        with liveness_lock:
            current_liveness = latest_liveness_result

        # 6. Construct and return the response immediately
        recognition_threshold = 0.5 # This is a threshold in the [0, 1] range, requiring score transformation
        
        # *** NEW: Map cosine similarity from [-1, 1] to the [0, 1] range ***
        # This is more intuitive, 0.5 means uncorrelated, 1 means a perfect match
        mapped_score = (best_match_score + 1) / 2
        
        if mapped_score > recognition_threshold:
            best_match_name = known_face_names[best_match_index]
        else:
            best_match_name = "Unknown"
            
        final_result = {
            "bbox": largest_face.bbox.astype(int).tolist(),
            "name": best_match_name,
            "confidence": float(mapped_score), # Return the mapped score
            "liveness": current_liveness
        }

        return jsonify({"results": [final_result]})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    initialize_models()
    worker_thread = threading.Thread(target=liveness_worker, daemon=True)
    worker_thread.start()
    app.run(host='0.0.0.0', port=5000, debug=False)
