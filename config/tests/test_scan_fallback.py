import io
import re
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config.config as app_config
from src.core.ocr_engine import OCREngine

# Prevent EasyOCR model download/load during unit test import of web.app
with patch.object(OCREngine, "reader", new=SimpleNamespace(readtext=lambda *a, **kw: [])):
    import web.app as web_app


def _make_png_bytes(width: int = 320, height: int = 320) -> bytes:
    img = np.full((height, width, 3), 140, dtype=np.uint8)
    cv2.putText(img, "LABEL", (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 4)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class _FakeDetector:
    def __init__(self, detections):
        self._detections = detections

    def is_model_ready(self) -> bool:
        return True

    def detect(self, img_bgr):
        return [dict(item) for item in self._detections]


class _FakeOCR:
    def __init__(self, box_texts, full_text=""):
        self._box_texts = list(box_texts)
        self._full_text = full_text
        self.full_image_calls = 0

    def extract_text(self, cropped):
        return self._box_texts.pop(0) if self._box_texts else ""

    def extract_full_image(self, img_bgr):
        self.full_image_calls += 1
        return self._full_text


def _all_six_detections():
    return [
        {"class_name": "GENERIC_NAME", "confidence": 0.9, "bbox": [10, 10, 80, 40]},
        {"class_name": "NET_QUANTITY", "confidence": 0.9, "bbox": [10, 50, 80, 80]},
        {"class_name": "MANUFACTURING_DATE", "confidence": 0.9, "bbox": [10, 90, 80, 120]},
        {"class_name": "MRP_BLOCK", "confidence": 0.9, "bbox": [10, 130, 80, 160]},
        {"class_name": "MANUFACTURER_DETAILS", "confidence": 0.9, "bbox": [10, 170, 80, 200]},
        {"class_name": "CONSUMER_CARE", "confidence": 0.9, "bbox": [10, 210, 80, 240]},
    ]


ALL_SIX_BOX_TEXTS = [
    "Potato Chips",
    "Net Wt 100 g",
    "MFG 01/05/2025",
    "MRP Rs. 20",
    "Manufactured by ABC Foods Pvt Ltd, Delhi 110001",
    "Consumer Care: care@abcfoods.in",
]


def _run_scan(detections, box_texts, full_text="", skip_flag=True):
    fake_det = _FakeDetector(detections)
    fake_ocr = _FakeOCR(box_texts, full_text=full_text)
    saved_calls = []

    def _fake_save_scan(**kwargs):
        saved_calls.append(kwargs)
        return 1

    png_bytes = _make_png_bytes()
    stdout_buf = io.StringIO()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_uploads = Path(tmpdir)
        with (
            patch.object(web_app, "UPLOADS_DIR", tmp_uploads),
            patch.object(web_app, "get_detector", return_value=fake_det),
            patch.object(web_app, "ocr_engine", fake_ocr),
            patch.object(web_app, "save_scan", side_effect=_fake_save_scan),
            patch.object(web_app, "SKIP_FALLBACK_WHEN_VERIFIED", skip_flag),
            patch.object(app_config, "SKIP_FALLBACK_WHEN_VERIFIED", skip_flag),
            redirect_stdout(stdout_buf),
        ):
            client = web_app.app.test_client()
            resp = client.post(
                "/scan",
                data={"file": (io.BytesIO(png_bytes), "label.png")},
                content_type="multipart/form-data",
            )

    assert resp.status_code == 302
    assert len(saved_calls) == 1
    return fake_ocr, saved_calls[0], stdout_buf.getvalue()


def test_skips_full_image_when_all_required_verified():
    fake_ocr, saved, output = _run_scan(
        _all_six_detections(),
        ALL_SIX_BOX_TEXTS,
        full_text="SHOULD NOT BE CALLED",
        skip_flag=True,
    )
    assert fake_ocr.full_image_calls == 0
    assert saved["status"] == "COMPLIANT"
    assert saved["missing_mandatory"] == []
    assert re.search(r"Scan time: \d+\.\d{2} s \(fallback used: no\)", output), output


def test_runs_full_image_when_mandatory_missing():
    # Omit CONSUMER_CARE from YOLO detections so per-box evaluation leaves it missing
    detections = _all_six_detections()[:-1]
    box_texts = ALL_SIX_BOX_TEXTS[:-1]
    fake_ocr, saved, output = _run_scan(
        detections,
        box_texts,
        full_text="Consumer Care: care@abcfoods.in",
        skip_flag=True,
    )
    assert fake_ocr.full_image_calls == 1
    assert saved["status"] == "COMPLIANT"
    assert saved["missing_mandatory"] == []
    assert re.search(r"Scan time: \d+\.\d{2} s \(fallback used: yes\)", output), output


def test_runs_full_image_when_mandatory_unresolved():
    # CONSUMER_CARE detected by YOLO, but box OCR text is empty -> unresolved
    box_texts = ALL_SIX_BOX_TEXTS[:-1] + [""]
    fake_ocr, saved, output = _run_scan(
        _all_six_detections(),
        box_texts,
        full_text="Consumer Care: care@abcfoods.in",
        skip_flag=True,
    )
    assert fake_ocr.full_image_calls == 1
    assert saved["status"] == "COMPLIANT"
    assert re.search(r"Scan time: \d+\.\d{2} s \(fallback used: yes\)", output), output


def test_flag_off_always_runs_full_image():
    fake_ocr, saved, output = _run_scan(
        _all_six_detections(),
        ALL_SIX_BOX_TEXTS,
        full_text="Extra text",
        skip_flag=False,
    )
    assert fake_ocr.full_image_calls == 1
    assert saved["status"] == "COMPLIANT"
    assert re.search(r"Scan time: \d+\.\d{2} s \(fallback used: yes\)", output), output


if __name__ == "__main__":
    assert app_config.SKIP_FALLBACK_WHEN_VERIFIED is True
    tests = [
        test_skips_full_image_when_all_required_verified,
        test_runs_full_image_when_mandatory_missing,
        test_runs_full_image_when_mandatory_unresolved,
        test_flag_off_always_runs_full_image,
    ]
    for fn in tests:
        fn()
    print(f"Passed {len(tests)}/{len(tests)} scan fallback tests.")
