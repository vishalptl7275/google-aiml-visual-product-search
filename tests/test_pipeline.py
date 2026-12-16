import os, sys, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from object_detector import detect_and_crop_product
from data_pipeline import CLASS_NAMES

def test_class_names_count():
    assert len(CLASS_NAMES) == 10

def test_tflite_exports_exist():
    for fname in ["models/product_fp32.tflite", "models/product_fp16.tflite", "models/product_int8.tflite"]:
        assert os.path.exists(fname) and os.path.getsize(fname) > 100_000

def test_int8_smaller_than_fp32():
    assert os.path.getsize("models/product_int8.tflite") < os.path.getsize("models/product_fp32.tflite") * 0.4

def test_roi_detector_crop():
    dummy = np.zeros((28, 28), dtype=np.uint8)
    dummy[6:22, 8:20] = 200
    crop, bbox, conf = detect_and_crop_product(dummy)
    assert crop.size > 0 and conf >= 0.65
