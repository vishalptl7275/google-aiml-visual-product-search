# Google AI-ML: Visual Product Classifier & Search Pipeline

An end-to-end Computer Vision and Edge AI capstone project built during the **AICTE–EduSkills Virtual Internship Program (Supported by Google for Developers)** in the **Google AI-ML** domain.

The pipeline trains a transfer-learning product classifier with **MobileNetV2**, quantizes it into **TensorFlow Lite (FP32, FP16, INT8)** for low-latency edge inference, crops regions of interest (ROI) using OpenCV, performs **cosine-similarity visual product search**, and serves predictions via a **FastAPI** backend.

## Architecture Overview

```text
Input Image ──▶ OpenCV ROI Cropper (object_detector.py)
                      │
                      ▼
       MobileNetV2 Transfer Learning Classifier (train_classifier.py)
                      │
        ┌─────────────┴─────────────┐
        ▼                           ▼
TFLite Quantization          Visual Embedding Search
(FP32 / FP16 / INT8)         (Cosine Similarity Catalog)
        │                           │
        └─────────────┬─────────────┘
                      ▼
         FastAPI REST Service (backend_api.py)
```

## Verified Benchmark Results (Google Colab T4 GPU + XNNPACK CPU)

| Metric / Stage | Configuration | Result |
| :--- | :--- | :--- |
| **Dataset** | Fashion-MNIST (`96×96` RGB) | 6,000 train / 1,000 test |
| **Transfer Learning** | MobileNetV2 (5 epochs) | **86.00%** Validation Accuracy |
| **Edge Quantization** | TFLite INT8 (XNNPACK CPU, 100 samples) | **81.00%** Accuracy |
| **Inference Latency** | TFLite INT8 (CPU average) | **4.16 ms / image** |
| **Automated Verification** | `pytest` (`tests/test_pipeline.py`) | **4 / 4 Passed** |

### Confusion Matrix (TFLite INT8 Evaluation)

[outputs/confusion_matrix.png]

## Repository Structure

```text
google-aiml-visual-product-search/
├── data_pipeline.py        # Fashion product dataset loading & 96x96 RGB preprocessing
├── train_classifier.py     # MobileNetV2 transfer-learning training script
├── export_tflite.py        # FP32, FP16, and INT8 TensorFlow Lite conversion
├── object_detector.py      # OpenCV ROI bounding-box cropper with confidence gate
├── product_search.py       # Cosine-similarity visual catalog search engine
├── evaluate_model.py       # Confusion matrix & TFLite latency benchmark
├── backend_api.py          # FastAPI REST API (/health, /api/v1/product-search)
├── labels.txt              # 10 fashion product class labels
├── requirements.txt        # Python dependencies
├── models/
│   ├── product_fp32.tflite # Full-precision TFLite model
│   ├── product_fp16.tflite # Float16 quantized TFLite model
│   └── product_int8.tflite # Full-integer INT8 quantized edge model
├── outputs/
│   └── confusion_matrix.png
└── tests/
    └── test_pipeline.py    # Automated pytest suite
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train MobileNetV2 classifier & export TFLite models
python train_classifier.py
python export_tflite.py

# 3. Run evaluation & latency benchmark
python evaluate_model.py

# 4. Run automated tests
pytest -v

# 5. Start FastAPI server
uvicorn backend_api:app --reload
```

## Author

- **Name:** Vishal Patel
- **Admission No.:** `24SCSE1180460`
- **Program:** B.Tech (Computer Science and Engineering), Galgotias University
- **Internship:** AICTE–EduSkills Virtual Internship Program — Google AI-ML
