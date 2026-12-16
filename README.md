# Google AI-ML: Visual Product Classifier & Search Pipeline

End-to-end Computer Vision and Edge AI capstone built during the AICTE-EduSkills Google AI-ML Virtual Internship.

## Key Modules
- `data_pipeline.py`: Fashion product dataset preprocessing & resizing (96x96 RGB)
- `train_classifier.py`: MobileNetV2 transfer learning classifier
- `export_tflite.py`: FP32, FP16, and INT8 TensorFlow Lite quantization & size audit
- `object_detector.py`: ROI bounding-box cropper with confidence gate
- `product_search.py`: Visual embedding cosine-similarity catalog search
- `evaluate_model.py`: Confusion matrix, classification report & TFLite latency benchmark
- `backend_api.py`: FastAPI REST endpoints (`/health`, `/api/v1/product-search`)
- `tests/test_pipeline.py`: Automated pytest verification suite
