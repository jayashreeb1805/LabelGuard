"""
LabelGuard AI - Dataset Verification Script
Standalone command to inspect, count, and validate the Legal Metrology YOLOv8 dataset.
Usage:
    python scripts/verify_dataset.py
"""

import sys
from pathlib import Path

# Add project root to sys.path so imports work smoothly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.dataset_validator import validate_dataset


def run_inspection():
    print("=" * 70)
    print("  LABELGUARD AI - DATASET INSPECTION & INTEGRITY CHECK")
    print("=" * 70)

    # 1. Validate original data.yaml
    report = validate_dataset(PROJECT_ROOT, yaml_filename="data.yaml")

    print(f"\n[1] YAML Configuration Check: data.yaml")
    print(f"    - File exists: {report['yaml_exists']}")
    if report["yaml_path_issues"]:
        print(f"    - [CRITICAL PATH ISSUES DETECTED IN data.yaml]:")
        for issue in report["yaml_path_issues"]:
            print(f"      * {issue}")
    else:
        print("    - All YAML paths resolve correctly.")

    print(f"\n[2] Classes in Dataset ({len(report.get('classes', []))} classes):")
    for idx, cname in enumerate(report.get("classes", [])):
        print(f"    - [{idx}] {cname}")

    print(f"\n[3] Image & Label Counts by Split:")
    print(f"    {'Split':<10} | {'Images':<8} | {'Labels':<8} | {'Boxes':<8} | {'Polygons':<8} | {'Pairing'}")
    print(f"    {'-'*65}")

    for s, info in report["splits"].items():
        pairing_status = "OK (1:1)" if not info["missing_labels"] and not info["missing_images"] else "MISMATCH"
        print(
            f"    {s:<10} | {info['image_count']:<8} | {info['label_count']:<8} | "
            f"{info['standard_box_count']:<8} | {info['polygon_box_count']:<8} | {pairing_status}"
        )

    print(f"    {'-'*65}")
    print(
        f"    {'TOTAL':<10} | {report['total_images']:<8} | {report['total_labels']:<8} | "
        f"{report['standard_boxes']:<8} | {report['polygon_annotations']:<8} | "
        f"Grand Total Instances: {report['total_boxes']}"
    )

    print(f"\n[4] Annotation Format Analysis:")
    print(f"    - Standard YOLO boxes (5 items: class xc yc w h): {report['standard_boxes']}")
    print(f"    - Polygon / segmentation annotations (>5 items): {report['polygon_annotations']}")
    if report["polygon_annotations"] > 0:
        unique_poly_files = {p['file'] for p in report['polygon_files']}
        print(f"      * Affected files: {len(unique_poly_files)} files in 'train/labels'")
        print(f"      * Affected classes in polygons:")
        poly_classes = {}
        for p in report["polygon_files"]:
            poly_classes[p["class"]] = poly_classes.get(p["class"], 0) + 1
        for p_cls, count in poly_classes.items():
            print(f"        - {p_cls}: {count} polygon annotations")

    print(f"\n[5] Class Distribution (Total Instances):")
    for idx, cname in enumerate(report.get("classes", [])):
        count = report["overall_class_counts"].get(cname, 0)
        print(f"    - {cname:<25}: {count:>4} instances")

    print(f"\n[6] Corrective Action & Status:")
    if report["yaml_path_issues"]:
        print("    - ISSUE: 'data.yaml' contains '../train/images' which points outside project root.")
        print("    - SOLUTION: 'data_corrected.yaml' has been created with proper paths ('train/images').")
        print("    - Original dataset has NOT been modified or overwritten.")
    else:
        print("    - Dataset is clean and ready.")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    run_inspection()

