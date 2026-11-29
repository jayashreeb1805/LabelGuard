"""
LabelGuard AI - YOLOv8 Model Training Script
Trains an Ultralytics YOLOv8 object detector on the Legal Metrology packaging dataset.
Usage:
    python scripts/train_yolo.py [--epochs 50] [--batch 8] [--model yolov8n.pt]
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import IMAGE_SIZE, MODELS_DIR


def train_model(
    model_name: str = "yolov8n.pt",
    epochs: int = 50,
    batch_size: int = 8,
    imgsz: int = IMAGE_SIZE,
    data_cfg: str = "data_detection.yaml",
    workers: int = 0,
    patience: int = 30,
):
    print("=" * 60)
    print("  LABELGUARD AI - YOLOV8 TRAINING PIPELINE")
    print("=" * 60)

    try:
        from ultralytics import YOLO
        import torch
    except ImportError:
        print("[ERROR] Required packages not found.")
        print("Please install them using: pip install ultralytics torch torchvision")
        sys.exit(1)

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[*] PyTorch Version : {torch.__version__}")
    print(f"[*] Training Device : {device} ({'GPU' if device == 0 else 'CPU'})")
    print(f"[*] Dataset Config  : {PROJECT_ROOT / data_cfg}")
    print(f"[*] Base Weights    : {model_name}")
    print(f"[*] Image Size      : {imgsz}")
    print(f"[*] Epochs          : {epochs}")
    print(f"[*] Batch Size      : {batch_size}")
    print(f"[*] DataLoader Workers : {workers}")

    data_yaml_path = PROJECT_ROOT / data_cfg
    if not data_yaml_path.exists():
        print(f"[ERROR] Dataset configuration file not found at: {data_yaml_path}")
        sys.exit(1)

    # Initialize model
    model = YOLO(model_name)

    # Begin training
    print("\n[*] Starting YOLOv8 training...")
    start_time = time.time()
    results = model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        workers=workers,
        project=str(PROJECT_ROOT / "runs" / "train"),
        name="labelguard_model",
        exist_ok=True,
        save=True,
        plots=True,
        patience=patience,
    )
    elapsed_time = time.time() - start_time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)

    # Locate and copy best weights to models/best.pt
    run_dir = Path(results.save_dir) if hasattr(results, "save_dir") else (PROJECT_ROOT / "runs" / "train" / "labelguard_model")
    trained_best = run_dir / "weights" / "best.pt"

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    destination = MODELS_DIR / "best.pt"

    if trained_best.exists():
        shutil.copy(trained_best, destination)
        file_size_mb = destination.stat().st_size / (1024 * 1024)
        print(f"\n[SUCCESS] Model training complete!")
        print(f"[+] Total Training Time: {minutes}m {seconds}s ({elapsed_time:.1f}s)")
        print(f"[+] Best weights saved to: {destination.resolve()} ({file_size_mb:.2f} MB)")

        # Print Evaluation Metrics
        if hasattr(results, "results_dict") and results.results_dict:
            rd = results.results_dict
            print("\n[+] Final Validation Metrics:")
            print(f"    - Precision (B) : {rd.get('metrics/precision(B)', 0):.4f}")
            print(f"    - Recall (B)    : {rd.get('metrics/recall(B)', 0):.4f}")
            print(f"    - mAP50 (B)     : {rd.get('metrics/mAP50(B)', 0):.4f}")
            print(f"    - mAP50-95 (B)  : {rd.get('metrics/mAP50-95(B)', 0):.4f}")
    else:
        print(f"\n[!] Training finished, but best.pt not found at: {trained_best}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 for LabelGuard AI")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs (default: 30)")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image resolution (default: 640)")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base model (default: yolov8n.pt)")
    parser.add_argument("--data", type=str, default="data_detection.yaml", help="Dataset config YAML")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers (default: 0 for Windows)")
    parser.add_argument("--patience", type=int, default=30, help="Early stopping patience (default: 30)")

    args = parser.parse_args()
    train_model(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        data_cfg=args.data,
        workers=args.workers,
        patience=args.patience,
    )

