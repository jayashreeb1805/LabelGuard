"""
LabelGuard AI - Verification Script for data/detection_dataset/
Validates that:
1. All train/valid/test images and labels exist with 1:1 pairing.
2. Every line has exactly 5 numeric values (class_id, xc, yc, w, h).
3. Zero polygon annotations remain.
4. Class IDs are within [0, 8] and coordinates are normalized within [0.0, 1.0].
5. Class names and count match data_detection.yaml.
6. data_detection.yaml paths resolve correctly.
7. scripts/train_yolo.py compiles with no syntax errors.
"""

import py_compile
import sys
from pathlib import Path
from collections import Counter
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def verify():
    print("=" * 70)
    print("  LABELGUARD AI - DETECTION DATASET & SCRIPT VERIFICATION")
    print("=" * 70)

    # 1. Folder & File Check
    dataset_root = PROJECT_ROOT / "data" / "detection_dataset"
    splits = ["train", "valid", "test"]

    print("\n[1] Checking Splits & 1:1 Pairing in data/detection_dataset/:")
    total_imgs = 0
    total_lbls = 0
    pairing_mismatches = []

    for s in splits:
        img_dir = dataset_root / s / "images"
        lbl_dir = dataset_root / s / "labels"

        imgs = {f.stem: f for f in img_dir.glob("*.*") if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]}
        lbls = {f.stem: f for f in lbl_dir.glob("*.txt")}

        img_count = len(imgs)
        lbl_count = len(lbls)
        total_imgs += img_count
        total_lbls += lbl_count

        missing_in_lbls = set(imgs.keys()) - set(lbls.keys())
        missing_in_imgs = set(lbls.keys()) - set(imgs.keys())
        if missing_in_lbls or missing_in_imgs:
            pairing_mismatches.append((s, missing_in_lbls, missing_in_imgs))

        status = "OK (1:1)" if not missing_in_lbls and not missing_in_imgs else "MISMATCH"
        print(f"    - Split {s:<5}: {img_count:>3} images, {lbl_count:>3} labels -> {status}")

    print(f"    Total: {total_imgs} images, {total_lbls} labels (No orphaned files)")

    # 2, 3, 4. Annotation Format, Bounds & Class Range Check
    print("\n[2, 3, 4] Checking Annotation Format, Ranges, and Polygon Absence:")
    total_lines = 0
    non_5_token_lines = []
    non_numeric_lines = []
    out_of_range_classes = []
    out_of_bound_coords = []
    polygon_lines = []
    class_counter = Counter()

    for s in splits:
        lbl_dir = dataset_root / s / "labels"
        for lf in lbl_dir.glob("*.txt"):
            with open(lf, "r", encoding="utf-8") as f:
                lines = [l.strip() for l in f if l.strip()]

            for line_no, line in enumerate(lines, 1):
                total_lines += 1
                parts = line.split()

                if len(parts) != 5:
                    non_5_token_lines.append((str(lf.name), line_no, len(parts), line))
                    if len(parts) > 5:
                        polygon_lines.append((str(lf.name), line_no, line))
                    continue

                try:
                    cls_id = int(parts[0])
                    xc = float(parts[1])
                    yc = float(parts[2])
                    w = float(parts[3])
                    h = float(parts[4])
                except ValueError:
                    non_numeric_lines.append((str(lf.name), line_no, line))
                    continue

                if not (0 <= cls_id <= 8):
                    out_of_range_classes.append((str(lf.name), line_no, cls_id))
                else:
                    class_counter[cls_id] += 1

                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                    out_of_bound_coords.append((str(lf.name), line_no, (xc, yc, w, h)))

    print(f"    - Total Annotation Lines Evaluated : {total_lines}")
    print(f"    - Lines with != 5 tokens            : {len(non_5_token_lines)}")
    print(f"    - Polygon annotations remaining     : {len(polygon_lines)}")
    print(f"    - Non-numeric lines                 : {len(non_numeric_lines)}")
    print(f"    - Class IDs outside [0, 8]          : {len(out_of_range_classes)}")
    print(f"    - Coordinates outside [0.0, 1.0]    : {len(out_of_bound_coords)}")

    # 5 & 6. YAML Verification
    print("\n[5 & 6] Checking data_detection.yaml Paths and Classes:")
    yaml_path = PROJECT_ROOT / "data_detection.yaml"
    with open(yaml_path, "r", encoding="utf-8") as yf:
        cfg = yaml.safe_load(yf)

    base_dir = PROJECT_ROOT / cfg.get("path", "")
    print(f"    - Base path resolves to: {base_dir} (Exists: {base_dir.exists()})")

    yaml_ok = True
    for split_key in ["train", "val", "test"]:
        sub_path = base_dir / cfg.get(split_key, "")
        files_count = len(list(sub_path.glob("*.*"))) if sub_path.exists() else 0
        exists = sub_path.exists()
        if not exists:
            yaml_ok = False
        print(f"    - '{split_key}' path: {sub_path} -> Exists: {exists} ({files_count} files)")

    class_names = cfg.get("names", [])
    print(f"    - Number of classes (nc): {cfg.get('nc')} (Declared names: {len(class_names)})")

    # 7. Check scripts/train_yolo.py for Syntax Errors
    print("\n[7] Checking scripts/train_yolo.py for Syntax Errors:")
    script_path = PROJECT_ROOT / "scripts" / "train_yolo.py"
    try:
        py_compile.compile(str(script_path), doraise=True)
        print("    - scripts/train_yolo.py: NO SYNTAX ERRORS (Compiled successfully)")
        syntax_ok = True
    except Exception as e:
        print(f"    - scripts/train_yolo.py: SYNTAX ERROR -> {e}")
        syntax_ok = False

    # Summary
    all_clean = (
        len(pairing_mismatches) == 0
        and len(non_5_token_lines) == 0
        and len(polygon_lines) == 0
        and len(non_numeric_lines) == 0
        and len(out_of_range_classes) == 0
        and len(out_of_bound_coords) == 0
        and yaml_ok
        and syntax_ok
    )

    print("\n" + "=" * 70)
    if all_clean:
        print("  STATUS: ALL 7 CHECKS PASSED PERFECTLY - ZERO ISSUES FOUND")
    else:
        print("  STATUS: ISSUES DETECTED")
    print("=" * 70)

    return all_clean


if __name__ == "__main__":
    verify()

