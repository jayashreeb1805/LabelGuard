"""
Dataset Validator Module for LabelGuard AI
Validates YOLO dataset integrity, counts splits, detects malformed/polygon annotations,
and verifies path resolution for YOLO training.
"""

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple
import yaml


def polygon_to_bbox(coords: List[float]) -> Tuple[float, float, float, float]:
    """
    Converts a flat list of polygon normalized coordinates [x1, y1, x2, y2, ...]
    into YOLO standard bounding box format (x_center, y_center, width, height).
    """
    xs = coords[0::2]
    ys = coords[1::2]
    min_x, max_x = max(0.0, min(xs)), min(1.0, max(xs))
    min_y, max_y = max(0.0, min(ys)), min(1.0, max(ys))

    w = max_x - min_x
    h = max_y - min_y
    xc = min_x + (w / 2.0)
    yc = min_y + (h / 2.0)
    return xc, yc, w, h


def validate_dataset(
    dataset_root: Path,
    yaml_filename: str = "data.yaml",
    expected_classes: List[str] = None,
) -> Dict[str, Any]:
    """
    Performs full inspection on the dataset folder structure, YAML configuration,
    split file counts, annotation formats, and class balance.
    """
    results: Dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "yaml_file": str(dataset_root / yaml_filename),
        "yaml_exists": False,
        "yaml_content": {},
        "yaml_path_issues": [],
        "splits": {},
        "total_images": 0,
        "total_labels": 0,
        "total_boxes": 0,
        "standard_boxes": 0,
        "polygon_annotations": 0,
        "polygon_files": [],
        "overall_class_counts": Counter(),
        "errors": [],
        "warnings": [],
    }

    yaml_path = dataset_root / yaml_filename
    if not yaml_path.exists():
        results["errors"].append(f"YAML configuration file not found at: {yaml_path}")
        return results

    results["yaml_exists"] = True
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            results["yaml_content"] = cfg
    except Exception as e:
        results["errors"].append(f"Failed to parse YAML file: {e}")
        return results

    classes = cfg.get("names", [])
    if isinstance(classes, dict):
        classes = [classes[i] for i in sorted(classes.keys())]
    results["classes"] = classes

    # Verify YAML relative paths
    for split_key in ["train", "val", "test"]:
        path_in_yaml = cfg.get(split_key)
        if not path_in_yaml:
            results["warnings"].append(f"Key '{split_key}' not defined in {yaml_filename}")
            continue

        resolved_path = (dataset_root / path_in_yaml).resolve()
        if not resolved_path.exists():
            issue = (
                f"Path '{path_in_yaml}' for '{split_key}' resolves to "
                f"'{resolved_path}' which DOES NOT exist."
            )
            results["yaml_path_issues"].append(issue)

    # Inspect physical splits: train, valid, test
    splits = ["train", "valid", "test"]
    for s in splits:
        img_dir = dataset_root / s / "images"
        lbl_dir = dataset_root / s / "labels"

        split_info = {
            "images_dir_exists": img_dir.exists(),
            "labels_dir_exists": lbl_dir.exists(),
            "image_count": 0,
            "label_count": 0,
            "missing_labels": [],
            "missing_images": [],
            "standard_box_count": 0,
            "polygon_box_count": 0,
            "class_distribution": Counter(),
        }

        if not img_dir.exists() or not lbl_dir.exists():
            results["errors"].append(f"Missing folder structure for split '{s}'")
            results["splits"][s] = split_info
            continue

        imgs = {f.stem: f for f in img_dir.glob("*.*") if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]}
        lbls = {f.stem: f for f in lbl_dir.glob("*.txt")}

        split_info["image_count"] = len(imgs)
        split_info["label_count"] = len(lbls)
        results["total_images"] += len(imgs)
        results["total_labels"] += len(lbls)

        # Check pairing
        img_stems = set(imgs.keys())
        lbl_stems = set(lbls.keys())
        split_info["missing_labels"] = list(img_stems - lbl_stems)
        split_info["missing_images"] = list(lbl_stems - img_stems)

        if split_info["missing_labels"]:
            results["warnings"].append(
                f"Split '{s}': {len(split_info['missing_labels'])} images have no matching label file."
            )
        if split_info["missing_images"]:
            results["warnings"].append(
                f"Split '{s}': {len(split_info['missing_images'])} label files have no matching image."
            )

        # Parse annotations in label files
        for stem, l_path in lbls.items():
            with open(l_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]

            for line_idx, line in enumerate(lines, 1):
                parts = line.split()
                if not parts:
                    continue

                try:
                    cls_id = int(parts[0])
                    coords = [float(p) for p in parts[1:]]
                except ValueError:
                    results["errors"].append(f"{l_path.name}:{line_idx} - Non-numeric values in line: {line}")
                    continue

                if cls_id < 0 or cls_id >= len(classes):
                    results["errors"].append(
                        f"{l_path.name}:{line_idx} - Invalid class ID {cls_id} (Expected 0..{len(classes)-1})"
                    )

                cls_name = classes[cls_id] if cls_id < len(classes) else f"UNKNOWN_{cls_id}"

                if len(parts) == 5:
                    # Standard bounding box: [cls, xc, yc, w, h]
                    split_info["standard_box_count"] += 1
                    results["standard_boxes"] += 1
                    xc, yc, w, h = coords
                    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0):
                        results["warnings"].append(
                            f"{l_path.name}:{line_idx} - Bounding box out of [0, 1] range: {coords}"
                        )
                elif len(parts) > 5 and len(parts) % 2 == 1:
                    # Polygon annotation: [cls, x1, y1, x2, y2, ...]
                    split_info["polygon_box_count"] += 1
                    results["polygon_annotations"] += 1
                    results["polygon_files"].append(
                        {
                            "split": s,
                            "file": l_path.name,
                            "line": line_idx,
                            "class": cls_name,
                            "point_count": len(coords) // 2,
                        }
                    )
                else:
                    results["errors"].append(
                        f"{l_path.name}:{line_idx} - Unexpected token count ({len(parts)})"
                    )

                split_info["class_distribution"][cls_name] += 1
                results["overall_class_counts"][cls_name] += 1
                results["total_boxes"] += 1

        results["splits"][s] = split_info

    return results

