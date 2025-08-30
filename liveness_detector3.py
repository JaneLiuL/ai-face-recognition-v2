# -*- coding: utf-8 -*-
# file: liveness_predictor.py
import os
import cv2
import numpy as np
import warnings
import torch
import sys

# --- Path and module imports ---
path = os.path.abspath(os.path.dirname(__file__))
if path not in sys.path:
    sys.path.insert(0, path)

from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name

warnings.filterwarnings("ignore")

class LivenessPredictor:
    def __init__(self, device_id=0):
        print("="*60)
        print("Initializing LivenessPredictor...")

        # --- GPU availability diagnostics ---
        if torch.cuda.is_available():
            print(f"✅ Success: PyTorch detected CUDA! Will use GPU (device_id={device_id})")
        else:
            print("❌ Warning: PyTorch did not detect CUDA! The model will run on the CPU, which will be very slow.")
            device_id = -1  # In AntiSpoofPredict, -1 represents the CPU

        model_dir = os.path.join(path, "resources", "anti_spoof_models")
        
        if not os.path.exists(model_dir):
            print(f"❌ Error: Model directory does not exist -> {model_dir}")
            raise FileNotFoundError(f"Model directory not found: {model_dir}")

        self.model_test = AntiSpoofPredict(device_id)
        self.image_cropper = CropImage()
        self.model_names = [name for name in os.listdir(model_dir) if name.endswith(('.pth', '.onnx'))]
        self.model_count = len(self.model_names)

        if self.model_count == 0:
            raise FileNotFoundError(f"No models found in {model_dir}")

        print(f"✅ Liveness detection models loaded successfully. Found {self.model_count} models in total.")
        print("="*60)

    def predict_batch(self, image_orig, bboxes):
        """
        Performs batch liveness detection on multiple faces within a single complete image.
        :param image_orig: The complete image in OpenCV format (numpy array).
        :param bboxes: A list of face coordinates detected from the complete image [[x1, y1, x2, y2], ...].
        :return: A list containing the liveness detection results for each face.
        """
        # Resize the image to match the aspect ratio used during model training
        new_width = int(image_orig.shape[0] * 3 / 4)
        image_resized = cv2.resize(image_orig, (new_width, image_orig.shape[0]))
        
        # Calculate scaling factors to convert coordinates
        scale_h = image_resized.shape[0] / image_orig.shape[0]
        scale_w = image_resized.shape[1] / image_orig.shape[1]

        batch_results = []

        for bbox_orig in bboxes:
            # Convert original coordinates to the coordinates of the resized image
            # Note: The bbox format for cropping needs to be [x, y, width, height]
            x1, y1, x2, y2 = bbox_orig
            bbox_resized = [int(x1 * scale_w), int(y1 * scale_h), int((x2 - x1) * scale_w), int((y2 - y1) * scale_h)]
            
            prediction = np.zeros((1, 3))
            
            for model_name in self.model_names:
                h_input, w_input, model_type, scale = parse_model_name(model_name)
                param = {
                    "org_img": image_resized, "bbox": bbox_resized,
                    "scale": scale, "out_w": w_input, "out_h": h_input, "crop": True,
                }
                if scale is None: param["crop"] = False
                
                img_cropped = self.image_cropper.crop(**param)
                # Pass the model path to the predict function
                model_path = os.path.join("resources", "anti_spoof_models", model_name)
                prediction += self.model_test.predict(img_cropped, model_path)

            label = np.argmax(prediction)
            value = prediction[0][label] / self.model_count

            result = {'class': 0 if label == 1 else 1, 'label': 'real' if label == 1 else 'fake', 'probability': float(value)}
            batch_results.append(result)
            
        return batch_results
