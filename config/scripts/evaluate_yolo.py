"""
LabelGuard AI - YOLOv8 Model Evaluation Script
Evaluates the trained model against the test dataset and outputs metrics (mAP, Precision, Recall).
Usage:
    python scripts/evaluate_yolo.py
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import MODELS_DIR, YOLO_MODEL_PATH


def evaluate_model(weights_path: Path = YOLO_MODEL_PATH, data_cfg: str = "data_corrected.yaml"):
    print("=" * 60)
    print("  LABELGUARD AI - MODEL EVALUATION ON TEST SET")
    print("=" * 60)

    if not weights_path.exists():
        print(f"[ERROR] Trained weights not found at: {weights_path}")
        print("Please train the model first by running: python scripts/train_yolo.py")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] ultralytics package not found. Run: pip install ultralytics")
        sys.exit(1)

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(PROJECT_ROOT / data_cfg),
        split="test",
        project=str(PROJECT_ROOT / "runs" / "val"),
        name="test_evaluation",
        exist_ok=True,
    )

    print("\n[+] Evaluation Summary:")
    print(f"    - mAP@50      : {metrics.box.map50:.4f}")
    print(f"    - mAP@50-95   : {metrics.box.map:.4f}")
    print(f"    - Mean Precision: {metrics.box.mp:.4f}")
    print(f"    - Mean Recall   : {metrics.box.mr:.4f}")


if __name__ == "__main__":
    evaluate_model()

