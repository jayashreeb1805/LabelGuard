"""
LabelGuard AI - Detection Dataset Preparation Script
Creates a clean, detection-ready copy of the dataset under data/detection_dataset/.
Converts polygon annotations into standard YOLO bounding boxes (xc, yc, w, h),
while preserving the original dataset completely untouched.
"""

import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ORIGINAL_SPLITS = ["train", "valid", "test"]
TARGET_DATASET_DIR = PROJECT_ROOT / "data" / "detection_dataset"


def polygon_to_bbox(coords):
    """
    Converts list of polygon normalized coordinates [x1, y1, x2, y2, ...]
    into YOLO standard bounding box format (xc, yc, w, h).
    """
    xs = coords[0::2]
    ys = coords[1::2]
    min_x = max(0.0, min(xs))
    max_x = min(1.0, max(xs))
    min_y = max(0.0, min(ys))
    max_y = min(1.0, max(ys))

    w = max_x - min_x
    h = max_y - min_y
    xc = min_x + (w / 2.0)
    yc = min_y + (h / 2.0)
    return xc, yc, w, h


def prepare_detection_dataset():
    print("=" * 65)
    print("  CREATING DETECTION-READY DATASET COPY")
    print("=" * 65)

    converted_count = 0
    preserved_box_count = 0
    total_files_processed = 0
    total_images_copied = 0

    converted_details = []

    for split in ORIGINAL_SPLITS:
        src_img_dir = PROJECT_ROOT / split / "images"
        src_lbl_dir = PROJECT_ROOT / split / "labels"

        dst_img_dir = TARGET_DATASET_DIR / split / "images"
        dst_lbl_dir = TARGET_DATASET_DIR / split / "labels"

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        # 1. Copy images
        for img_path in src_img_dir.glob("*.*"):
            if img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                shutil.copy2(img_path, dst_img_dir / img_path.name)
                total_images_copied += 1

        # 2. Process and copy labels
        for lbl_path in src_lbl_dir.glob("*.txt"):
            total_files_processed += 1
            dst_lbl_path = dst_lbl_dir / lbl_path.name

            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]

            new_lines = []
            for line_idx, line in enumerate(lines, 1):
                parts = line.split()
                if not parts:
                    continue

                cls_id = int(parts[0])

                if len(parts) == 5:
                    # Preserved bounding box
                    new_lines.append(line)
                    preserved_box_count += 1
                elif len(parts) > 5 and len(parts) % 2 == 1:
                    # Polygon to convert
                    coords = [float(p) for p in parts[1:]]
                    xc, yc, w, h = polygon_to_bbox(coords)
                    converted_line = f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
                    new_lines.append(converted_line)
                    converted_count += 1
                    converted_details.append(
                        f"  Split: {split:<5} | File: {lbl_path.name} | Line: {line_idx} | Class ID: {cls_id} | Points: {len(coords)//2} -> Bbox [xc={xc:.4f}, yc={yc:.4f}, w={w:.4f}, h={h:.4f}]"
                    )
                else:
                    raise ValueError(f"Unexpected token count ({len(parts)}) in {lbl_path}:{line_idx}")

            with open(dst_lbl_path, "w", encoding="utf-8") as f:
                for nl in new_lines:
                    f.write(nl + "\n")

    print(f"\n[+] Images copied           : {total_images_copied}")
    print(f"[+] Label files processed   : {total_files_processed}")
    print(f"[+] Standard boxes preserved: {preserved_box_count}")
    print(f"[+] Polygon annotations converted: {converted_count}")
    print(f"[+] Total target annotations: {preserved_box_count + converted_count}")

    print("\n[+] Conversion Details:")
    for detail in converted_details:
        print(detail)

    return converted_count, preserved_box_count


if __name__ == "__main__":
    prepare_detection_dataset()

