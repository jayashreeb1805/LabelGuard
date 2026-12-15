import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.ocr_engine import OCREngine
from src.utils.model_info import get_model_version, load_model_card

with patch.object(OCREngine, "reader", new=SimpleNamespace(readtext=lambda *a, **kw: [])):
    import web.app as web_app


def _make_png_bytes(width: int = 320, height: int = 320) -> bytes:
    img = np.full((height, width, 3), 140, dtype=np.uint8)
    cv2.putText(img, "LABEL", (40, 160), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 4)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class _FakeDetector:
    def is_model_ready(self) -> bool:
        return True

    def detect(self, img_bgr):
        return []


class _FakeOCR:
    def extract_text(self, cropped):
        return ""

    def extract_full_image(self, img_bgr):
        return ""


def test_model_cards_load():
    best_card = load_model_card(PROJECT_ROOT / "models" / "model_card_best.json")
    ep30_card = load_model_card(PROJECT_ROOT / "models" / "model_card_best_30ep.json")

    assert best_card["name"] == "best"
    assert best_card["epochs"] == 100
    assert len(best_card["weights_sha256"]) == 64

    assert ep30_card["name"] == "best_30ep"
    assert ep30_card["epochs"] == 30
    assert len(ep30_card["weights_sha256"]) == 64


def test_model_version_format():
    card = load_model_card()
    version = get_model_version()
    expected = f"yolov8n-100ep-{card['weights_sha256'][:8]}"
    assert version == expected
    assert re.fullmatch(r"yolov8n-100ep-[0-9a-f]{8}", version), version


def test_health_endpoint_keys():
    client = web_app.app.test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert set(data.keys()) >= {"status", "model_version", "db_ok"}
    assert data["model_version"] == get_model_version()
    assert isinstance(data["db_ok"], bool)


def test_scan_writes_jsonl_log_line():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        logs_dir = tmp / "logs"
        uploads_dir = tmp / "uploads"
        img_path = tmp / "sample.png"
        img_path.write_bytes(_make_png_bytes())

        with (
            patch.object(web_app, "LOGS_DIR", logs_dir),
            patch.object(web_app, "UPLOADS_DIR", uploads_dir),
            patch.object(web_app, "get_detector", return_value=_FakeDetector()),
            patch.object(web_app, "ocr_engine", _FakeOCR()),
            patch.object(web_app, "save_scan", return_value=1),
        ):
            web_app.process_image(img_path, original_filename="sample.png")

            # Close handler before TemporaryDirectory cleanup on Windows
            logger = web_app._get_scan_logger()
            for handler in list(logger.handlers):
                handler.close()
                logger.removeHandler(handler)

        log_file = logs_dir / "scans.jsonl"
        assert log_file.exists(), "logs/scans.jsonl was not created"
        lines = log_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert set(entry.keys()) >= {
            "timestamp",
            "filename",
            "model_version",
            "status",
            "score",
            "scan_time_s",
            "fallback_used",
            "rejected",
        }
        assert entry["filename"] == "sample.png"
        assert entry["model_version"] == get_model_version()
        assert entry["rejected"] is False


if __name__ == "__main__":
    tests = [
        test_model_cards_load,
        test_model_version_format,
        test_health_endpoint_keys,
        test_scan_writes_jsonl_log_line,
    ]
    for fn in tests:
        fn()
    print(f"Passed {len(tests)}/{len(tests)} model info tests.")
