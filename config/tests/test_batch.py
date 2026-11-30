import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.ocr_engine import OCREngine

with patch.object(OCREngine, "reader", new=SimpleNamespace(readtext=lambda *a, **kw: [])):
    import web.app as web_app


EXPECTED_KEYS = {
    "filename",
    "rejected",
    "reasons",
    "status",
    "score",
    "missing_items",
    "inconsistencies",
    "scan_time",
    "scan_id",
}


def test_process_image_on_two_sample_images():
    sample_dir = PROJECT_ROOT / "sample_images"
    images = sorted(
        p for p in sample_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )[:2]
    assert len(images) == 2, f"Expected at least 2 sample images, found {len(images)}"

    for img_path in images:
        result = web_app.process_image(img_path)
        assert isinstance(result, dict), type(result)
        missing_keys = EXPECTED_KEYS - set(result.keys())
        assert not missing_keys, f"Missing keys in result for {img_path.name}: {missing_keys}"
        assert result["filename"] == img_path.name
        assert isinstance(result["rejected"], bool)
        assert isinstance(result["reasons"], list)
        assert isinstance(result["missing_items"], list)
        assert isinstance(result["inconsistencies"], list)
        assert isinstance(result["scan_time"], (int, float))
        if not result["rejected"]:
            assert result["scan_id"] is not None
            assert result["status"] in {"COMPLIANT", "NON_COMPLIANT", "UNSURE", "PARTIAL"}


if __name__ == "__main__":
    test_process_image_on_two_sample_images()
    print("Passed 1/1 batch tests.")
