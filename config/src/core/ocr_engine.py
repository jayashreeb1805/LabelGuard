"""
OCR Engine Module for LabelGuard AI.
Uses EasyOCR with preprocessing. Reads detected regions, and also reads the
whole label in tiles so small print (MRP, dates, address) is found.
"""

from typing import List, Optional
import re
import time
import traceback
import cv2
import numpy as np


class OCREngine:

    def __init__(self, languages: Optional[List[str]] = None, gpu: bool = False):
        self.languages = languages or ["en"]
        self.gpu = gpu
        self._reader = None

    @property
    def reader(self):
        if self._reader is None:
            import easyocr
            self._reader = easyocr.Reader(self.languages, gpu=self.gpu)
        return self._reader

    # ------------------------------------------------------------------
    def extract_text(self, cropped_image: np.ndarray,
                     apply_enhancement: bool = False) -> str:
        """OCR for a single cropped region (tries 3 preprocessing versions)."""

        if cropped_image is None or cropped_image.size == 0:
            return ""

        try:
            image = cropped_image.copy()

            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image

            if max(gray.shape[:2]) < 1000:
                gray = cv2.resize(gray, None, fx=2, fy=2,
                                  interpolation=cv2.INTER_CUBIC)

            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)

            threshold = cv2.adaptiveThreshold(
                enhanced, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31, 11
            )

            images = [gray, enhanced, threshold] if apply_enhancement else [gray]

            best_text = ""
            best_score = -1

            for processed in images:
                results = self.reader.readtext(
                    processed,
                    detail=1,
                    paragraph=False,
                    text_threshold=0.6,
                    low_text=0.3
                )

                valid = [(r[1], r[2]) for r in results if r[2] >= 0.30]
                text = " ".join(v[0] for v in valid)
                score = sum(v[1] for v in valid)

                if score > best_score:
                    best_score = score
                    best_text = text

            return re.sub(r"\s+", " ", best_text).strip()

        except Exception:
            traceback.print_exc()
            return ""

    # ------------------------------------------------------------------
    def extract_full_image(self, image: np.ndarray) -> str:
        """Read the whole label in a single pass without tiling."""

        if image is None or image.size == 0:
            return ""

        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image

            h, w = gray.shape[:2]
            longest = max(h, w)

            if longest > 0:
                interp = cv2.INTER_AREA if longest > 1280 else cv2.INTER_CUBIC
                if h >= w:
                    new_h = 1280
                    new_w = max(1, int(round(w * 1280.0 / h)))
                else:
                    new_w = 1280
                    new_h = max(1, int(round(h * 1280.0 / w)))
                gray = cv2.resize(gray, (new_w, new_h), interpolation=interp)

            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)

            results = self.reader.readtext(
                gray,
                detail=1,
                paragraph=False,
                text_threshold=0.5,
                low_text=0.25,
                batch_size=8
            )

            items = []
            for box, txt, conf in results:
                if conf < 0.20:
                    continue
                top = min(p[1] for p in box)
                left = min(p[0] for p in box)
                items.append((round(top / 25), left, txt))

            items.sort()
            return re.sub(r"\s+", " ", " ".join(i[2] for i in items)).strip()

        except Exception:
            traceback.print_exc()
            return ""

    # ------------------------------------------------------------------
    def extract_detected_regions(self, image: np.ndarray, detections: list) -> list:
        """OCR each YOLO region, then also OCR the whole label."""

        from src.utils.image_utils import crop_bbox

        extracted = []

        for detection in detections or []:
            crop = crop_bbox(image, detection["bbox"])

            if crop is None or crop.size == 0:
                continue

            text = self.extract_text(crop)

            extracted.append({
                "class_name": detection["class_name"],
                "confidence": detection["confidence"],
                "bbox": detection["bbox"],
                "extracted_text": text
            })

        if image is not None and image.size > 0:
            print("[OCR] Reading full label...")
            full_text = self.extract_full_image(image)
            print("[OCR] Full image text:", repr(full_text[:1500]))

            if full_text:
                height, width = image.shape[:2]
                extracted.append({
                    "class_name": "full_image",
                    "confidence": 0.0,
                    "bbox": [0, 0, width, height],
                    "extracted_text": full_text
                })

        return extracted