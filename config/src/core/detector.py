"""
YOLOv8 Detection Module for LabelGuard AI
Loads trained YOLOv8 model weights and performs packaging declaration detection.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np

from config.config import (
    CLASS_ID_TO_NAME,
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    YOLO_IMGSZ,
    YOLO_MODEL_PATH,
)


class PackageDeclarationDetector:
    """Ultralytics YOLOv8 inference wrapper for packaged product declarations."""

    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        self.model_path = Path(model_path) if model_path else YOLO_MODEL_PATH
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Loads YOLO model if weights exist; otherwise keeps model as None."""
        if not self.model_path.exists():
            # Model has not been trained yet
            self.model = None
            return

        try:
            from ultralytics import YOLO
            self.model = YOLO(str(self.model_path))
        except ImportError:
            raise ImportError(
                "The 'ultralytics' package is not installed. Please install it using: pip install ultralytics"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model from {self.model_path}: {e}")

    def is_model_ready(self) -> bool:
        """Checks if a trained model weight file is loaded and ready."""
        return self.model is not None

    def detect(
        self,
        image: Union[str, Path, np.ndarray],
        conf_threshold: float = CONFIDENCE_THRESHOLD,
        iou_threshold: float = IOU_THRESHOLD,
        imgsz: int = YOLO_IMGSZ,
    ) -> List[Dict[str, Any]]:
        """
        Runs object detection on the provided image.
        Returns a list of detected declarations with bounding box coordinates,
        class names, and confidence scores.
        """
        if not self.is_model_ready():
            raise FileNotFoundError(
                f"Model weights not found at '{self.model_path}'. "
                "Please train the model first by running: python scripts/train_yolo.py"
            )

        results = self.model.predict(
            source=image,
            conf=conf_threshold,
            iou=iou_threshold,
            imgsz=imgsz,
            verbose=False,
        )

        detections: List[Dict[str, Any]] = []
        if not results:
            return detections

        first_res = results[0]
        boxes = first_res.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
            int_xyxy = [int(round(coord)) for coord in xyxy]

            cls_name = (
                CLASS_ID_TO_NAME.get(cls_id)
                or (first_res.names[cls_id] if hasattr(first_res, "names") else f"CLASS_{cls_id}")
            )

            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "bbox": int_xyxy,  # [x1, y1, x2, y2]
                }
            )

        # Sort detections by confidence descending
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections

