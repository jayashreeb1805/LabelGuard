"""
Image Utility Module for LabelGuard AI
Handles image reading, preprocessing for OCR, drawing bounding boxes, and visual report generation.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

# Lazy import check for cv2
try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    cv2 = None
    HAS_OPENCV = False

# Distinct colors for each class (BGR format for OpenCV)
CLASS_COLORS = {
    "CONSUMER_CARE": (255, 102, 0),       # Blue-ish orange
    "COUNTRY_OF_ORIGIN": (0, 165, 255),    # Orange
    "EXPIRY_DATE": (0, 0, 255),            # Red
    "GENERIC_NAME": (255, 0, 128),         # Purple
    "MANUFACTURER_DETAILS": (0, 204, 255), # Yellow
    "MANUFACTURING_DATE": (0, 128, 255),   # Amber
    "MRP_BLOCK": (0, 255, 0),              # Green
    "NET_QUANTITY": (255, 255, 0),         # Cyan
    "UNIT_SALE_PRICE": (204, 0, 204),      # Magenta
}


def _require_opencv():
    if not HAS_OPENCV:
        raise ImportError(
            "The 'opencv-python' package is required for this operation. "
            "Please install it using: pip install opencv-python"
        )


def load_image(image_path: Union[str, Path]) -> Optional[np.ndarray]:
    """Loads an image from disk using OpenCV with unicode path support."""
    _require_opencv()
    path_str = str(image_path)
    img_array = np.fromfile(path_str, dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return img


def save_image(image: np.ndarray, output_path: Union[str, Path]) -> bool:
    """Saves an image to disk, ensuring directory exists."""
    _require_opencv()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix
    success, encoded_img = cv2.imencode(ext, image)
    if success:
        with open(output_path, "wb") as f:
            encoded_img.tofile(f)
        return True
    return False


def preprocess_for_ocr(crop_bgr: np.ndarray) -> np.ndarray:
    """
    Applies image enhancement pipeline to improve OCR accuracy on packaging labels:
    1. Grayscale conversion
    2. Resizing for small text regions
    3. Bilateral filtering for noise reduction while keeping edges sharp
    4. Adaptive thresholding / Otsu binarization
    """
    _require_opencv()
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    if h < 60 or w < 100:
        scale = max(2.0, 120.0 / max(h, 1))
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    denoised = cv2.bilateralFilter(gray, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    return enhanced


def crop_bbox(image: np.ndarray, bbox: List[int], margin_ratio: float = 0.05) -> np.ndarray:
    """
    Crops a rectangular bounding box [x1, y1, x2, y2] from an image with safety margin.
    """
    img_h, img_w = image.shape[:2]
    x1, y1, x2, y2 = bbox

    # Add small margin for text context
    bw = x2 - x1
    bh = y2 - y1
    mx = int(bw * margin_ratio)
    my = int(bh * margin_ratio)

    cx1 = max(0, x1 - mx)
    cy1 = max(0, y1 - my)
    cx2 = min(img_w, x2 + mx)
    cy2 = min(img_h, y2 + my)

    return image[cy1:cy2, cx1:cx2]


def draw_detections(
    image: np.ndarray,
    detections: List[Dict],
    show_labels: bool = True,
) -> np.ndarray:
    """
    Draws colored bounding boxes and class labels onto a copy of the image.
    detections list item format: {'class_name': str, 'confidence': float, 'bbox': [x1, y1, x2, y2]}
    """
    _require_opencv()
    annotated = image.copy()
    for det in detections:
        cls_name = det.get("class_name", "UNKNOWN")
        conf = det.get("confidence", 0.0)
        x1, y1, x2, y2 = det.get("bbox", [0, 0, 0, 0])

        color = CLASS_COLORS.get(cls_name, (0, 255, 0))

        # Draw box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        if show_labels:
            label = f"{cls_name} {conf:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

            # Draw background tag for text readability
            tag_y1 = max(0, y1 - th - baseline - 4)
            tag_y2 = y1
            cv2.rectangle(annotated, (x1, tag_y1), (x1 + tw + 6, tag_y2), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + 3, y1 - baseline - 2),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

    return annotated
