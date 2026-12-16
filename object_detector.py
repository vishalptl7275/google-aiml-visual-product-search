import cv2
import numpy as np

def detect_and_crop_product(gray_image: np.ndarray, min_area_ratio: float = 0.05):
    """Detects primary product bounding box (ROI) and returns cropped image + bbox."""
    img = gray_image.astype(np.uint8)
    _, thresh = cv2.threshold(img, 20, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = img.shape[:2]
    if not contours:
        return img, (0, 0, w, h), 0.0
    largest = max(contours, key=cv2.contourArea)
    area_ratio = cv2.contourArea(largest) / float(h * w)
    x, y, bw, bh = cv2.boundingRect(largest)
    confidence = min(0.99, round(0.65 + area_ratio * 0.5, 2)) if area_ratio >= min_area_ratio else 0.30
    crop = img[y:y+bh, x:x+bw]
    return crop, (x, y, bw, bh), confidence
