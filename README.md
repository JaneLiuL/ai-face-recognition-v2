# AI Face Recognition with Liveness Detection

A comprehensive AI-powered face recognition system that combines real-time face detection, recognition, and anti-spoofing (liveness detection) capabilities. This project provides both a web interface and REST API for face recognition applications.

## 🚀 Features

- **Real-time Face Recognition**: High-accuracy face recognition using InsightFace
- **Liveness Detection**: Anti-spoofing capabilities to detect fake faces and photos
- **GPU Acceleration**: Optimized for both CUDA GPU and CPU execution
- **Web Interface**: User-friendly HTML interface for live camera feed
- **REST API**: RESTful endpoints for integration with other applications
- **Docker Support**: Containerized deployment with Docker
- **Known Faces Database**: Support for registering and recognizing known individuals

## 🏗️ Architecture

The system consists of several key components:

- **Face Server** (`face_server3.py`): Flask-based REST API server
- **Liveness Detector** (`liveness_detector3.py`): Anti-spoofing prediction module
- **Model Library** (`src/model_lib/`): Neural network models for face analysis
- **Data Processing** (`src/data_io/`): Image preprocessing and data loading utilities
- **Web Interface** (`index.html`): Frontend for real-time camera interaction

### Core Models

- **MiniFASNet**: Lightweight anti-spoofing networks (V1, V2, SE variants)
- **MobileFaceNet**: Pruned mobile-optimized face recognition models
- **MultiFTNet**: Multi-task face analysis network
- **InsightFace**: State-of-the-art face recognition and analysis

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (optional, but recommended for better performance)
- Docker (optional, for containerized deployment)

### Option 1: Local Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd ai-face-recognition-local
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download InsightFace models**
   ```bash
   # The system will automatically download models on first run
   # Or manually place buffalo_l model in ~/.insightface/models/
   ```

4. **Set up known faces database**
   ```bash
   mkdir known_faces
   # Add face images (jpg, png) named as person_name.jpg
   ```

### Option 2: Docker Deployment

1. **Build the Docker image**
   ```bash
   docker build -t ai-face-recognition .
   ```

2. **Run the container**
   ```bash
   docker run -p 5000:5000 ai-face-recognition
   ```

## 🚀 Usage

### Starting the Server

```bash
python face_server3.py
```

The server will start on `http://localhost:5000` with the following initialization:

- ✅ GPU detection and optimization
- ✅ InsightFace model loading
- ✅ Liveness detection model initialization
- ✅ Known faces database loading

### Web Interface

1. Open `index.html` in a web browser
2. Allow camera access when prompted
3. The interface will show:
   - Real-time camera feed
   - Face detection bounding boxes
   - Recognition results with confidence scores
   - Liveness detection status

### REST API Endpoints

#### Health Check
```bash
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "message": "AI Face Recognition service is running"
}
```

#### Face Recognition
```bash
POST /recognize
```

**Parameters:**
- `file`: Image file (multipart/form-data)

**Response:**
```json
{
  "results": [
    {
      "bbox": [x1, y1, x2, y2],
      "name": "person_name",
      "confidence": 0.85,
      "liveness": {
        "class": 1,
        "label": "real",
        "probability": 0.92
      }
    }
  ]
}
```

### Python API Usage

```python
import requests

# Recognize face from image
with open('image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:5000/recognize',
        files={'file': f}
    )
    
result = response.json()
print(f"Recognition: {result['results'][0]['name']}")
print(f"Confidence: {result['results'][0]['confidence']}")
print(f"Liveness: {result['results'][0]['liveness']['label']}")
```

## 📁 Project Structure

```
ai-face-recognition-local/
├── src/
│   ├── data_io/              # Data processing utilities
│   │   ├── dataset_folder.py
│   │   ├── dataset_loader.py
│   │   ├── functional.py
│   │   └── transform.py
│   ├── model_lib/            # Neural network models
│   │   ├── MiniFASNet.py     # Anti-spoofing networks
│   │   ├── MobileFaceNetPruned.py
│   │   └── MultiFTNet.py
│   ├── anti_spoof_predict.py # Anti-spoofing prediction logic
│   ├── default_config.py     # Training configurations
│   ├── generate_patches.py   # Image patch generation
│   ├── train_main.py         # Training script
│   └── utility.py            # Utility functions
├── face_server3.py           # Main Flask server
├── liveness_detector3.py     # Liveness detection wrapper
├── index.html               # Web interface
├── dockerfile               # Docker configuration
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## ⚙️ Configuration

### GPU vs CPU Mode

The system automatically detects and uses GPU acceleration when available:

- **GPU Mode**: Uses CUDA for faster inference
- **CPU Mode**: Fallback option with slower performance

### Known Faces Setup

1. Create a `known_faces/` directory
2. Add face images named as `person_name.jpg`
3. Supported formats: `.jpg`, `.jpeg`, `.png`
4. One face per image for best results

### Model Configuration

The system uses multiple anti-spoofing models for robust liveness detection:

- Models are automatically loaded from `resources/anti_spoof_models/`
- Ensemble prediction from multiple models
- Configurable confidence thresholds

## 🔧 Advanced Configuration

### Recognition Threshold

Modify the recognition threshold in `face_server3.py`:

```python
recognition_threshold = 0.5  # Adjust between 0.0 - 1.0
```

### Liveness Detection Sensitivity

Adjust liveness detection parameters in `liveness_detector3.py` for different use cases.

### Performance Optimization

- **Batch Processing**: Process multiple faces simultaneously
- **Queue Management**: Asynchronous liveness detection
- **Memory Management**: Efficient model loading and caching

## 🧪 Testing

### Unit Tests

```bash
# Run model tests
python -m pytest tests/

# Test individual components
python src/anti_spoof_predict.py
python liveness_detector3.py
```

### Performance Testing

```bash
# Benchmark recognition speed
curl -X POST -F "file=@test_image.jpg" http://localhost:5000/recognize
```

## 📊 Performance

### Typical Performance Metrics

- **Face Detection**: ~50ms per image (GPU)
- **Face Recognition**: ~30ms per face (GPU)
- **Liveness Detection**: ~100ms per face (GPU)
- **Total Processing**: ~200ms per image (GPU)

### Hardware Requirements

- **Minimum**: 4GB RAM, Intel i5 or equivalent
- **Recommended**: 8GB RAM, NVIDIA GTX 1060 or better
- **Optimal**: 16GB RAM, NVIDIA RTX 3060 or better

## 🔒 Security Considerations

- Input validation for uploaded images
- Rate limiting for API endpoints
- Secure model file storage
- Privacy-compliant face data handling

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🎯 Use Cases

- **Access Control**: Secure building/room access
- **Attendance Systems**: Automated attendance tracking
- **Security Surveillance**: Real-time person identification
- **Customer Analytics**: Retail customer recognition
- **Mobile Applications**: Face-based authentication

## 🛟 Troubleshooting

### Common Issues

1. **CUDA not detected**
   ```bash
   # Verify CUDA installation
   nvidia-smi
   python -c "import torch; print(torch.cuda.is_available())"
   ```

2. **Model loading errors**
   ```bash
   # Check model files in resources directory
   ls -la resources/anti_spoof_models/
   ```

3. **Camera access denied**
   - Ensure browser permissions are granted
   - Check camera device availability

### Performance Issues

- Reduce input image resolution for faster processing
- Use CPU mode if GPU memory is insufficient
- Optimize batch size for your hardware

## 📞 Support

For questions, issues, or contributions:

- Create an issue on GitHub
- Check the troubleshooting section
- Review the documentation

---

*Built with ❤️ for secure and reliable face recognition applications*
