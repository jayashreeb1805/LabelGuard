"""
Evaluates image quality metrics on the test dataset to help tune quality thresholds.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import ALLOWED_EXTENSIONS
from src.utils.image_utils import check_image_quality, load_image


def main() -> None:
    images_dir = PROJECT_ROOT / "data" / "detection_dataset" / "test" / "images"
    if not images_dir.exists():
        print(f"Images directory not found: {images_dir}")
        sys.exit(1)

    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lstrip(".").lower() in ALLOWED_EXTENSIONS
    )

    passed = 0
    for img_path in image_paths:
        img_bgr = load_image(img_path)
        result = check_image_quality(img_bgr)
        status = "OK" if result["ok"] else "NOT OK"
        if result["ok"]:
            passed += 1

        line = (
            f"{img_path.name}: {status} | "
            f"blur={result['blur']:.2f}, "
            f"brightness={result['brightness']:.2f}, "
            f"glare_pct={result['glare_pct']:.2f}%"
        )
        if result["reasons"]:
            line += f" | reasons={', '.join(result['reasons'])}"
        print(line)

    print(f"\nSummary: {passed}/{len(image_paths)} images passed")


if __name__ == "__main__":
    main()
