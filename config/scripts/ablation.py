"""
LabelGuard AI - Ablation Study Script
Compares yolo_only, fallback_only, and hybrid compliance detection modes
on data/detection_dataset/test/images by running YOLO and full-image OCR once
per image and reusing the results across all three modes.

Usage:
    python scripts/ablation.py [--limit N]
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import yaml

# Add project root (config/) to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import MANDATORY_DECLARATIONS, YOLO_MODEL_PATH
from src.core.compliance_engine import ComplianceEngine
from src.core.detector import PackageDeclarationDetector
from src.core.ocr_engine import OCREngine
from src.utils.image_utils import crop_bbox, load_image


MODES = ("yolo_only", "fallback_only", "hybrid")


def load_class_mapping(yaml_path: Path) -> Dict[int, str]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data.get("names", [])
    return {idx: name for idx, name in enumerate(names)}


def load_ground_truth(label_path: Path, id_to_name: Dict[int, str]) -> Set[str]:
    gt: Set[str] = set()
    if not label_path.exists():
        return gt
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls_id = int(parts[0])
            if cls_id in id_to_name:
                gt.add(id_to_name[cls_id])
    return gt


def load_ground_truth_csv(csv_path: Path) -> Dict[str, Set[str]]:
    truth: Dict[str, Set[str]] = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_name = (row.get("image") or "").strip()
            if not image_name:
                continue
            raw_classes = row.get("classes") or ""
            truth[image_name] = {
                cls.strip() for cls in raw_classes.split(";") if cls.strip()
            }
    return truth


def evaluate_yolo_only(
    compliance_engine: ComplianceEngine,
    enhanced_detections: List[dict],
    yolo_declarations_text: Dict[str, str],
    required_set: Set[str],
) -> Tuple[Set[str], str]:
    """Evaluate declarations using only YOLO detections and their cropped OCR text."""
    detected_classes = {
        d.get("class_name")
        for d in enhanced_detections
        if d.get("class_name")
    }

    found: Set[str] = set()
    verified = 0
    required_total = len(required_set)
    missing: List[str] = []
    unresolved: List[str] = []

    for class_name in compliance_engine.rules:
        is_required = class_name in required_set
        is_detected = class_name in detected_classes
        text = (yolo_declarations_text.get(class_name, "") or "").strip()

        validity = None
        if is_detected and text and not text.startswith("[OCR Error:"):
            validity, _ = compliance_engine._validate_text(class_name, text)

        if validity is not True:
            if not is_detected:
                validity = False
            elif not text or text.startswith("[OCR Error:"):
                validity = None

        if validity is True:
            found.add(class_name)

        if is_required:
            if validity is True:
                verified += 1
            elif validity is False:
                missing.append(class_name)
            else:
                unresolved.append(class_name)

    if missing:
        status = "NON_COMPLIANT"
    elif unresolved:
        status = "UNSURE"
    elif required_total > 0 and verified == required_total:
        status = "COMPLIANT"
    else:
        status = "UNSURE"

    inconsistencies = compliance_engine._check_consistency(yolo_declarations_text)
    if inconsistencies and not missing:
        status = "UNSURE"

    return found, status


def compute_counts(pred: Set[str], gt: Set[str], subset: Set[str]) -> Tuple[int, int, int]:
    p = pred & subset
    g = gt & subset
    tp = len(p & g)
    fp = len(p - g)
    fn = len(g - p)
    return tp, fp, fn


def prf1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def run_ablation(
    limit: int | None = None,
    images_dir: Path | None = None,
    truth_csv: Path | None = None,
    out_dir: Path | None = None,
) -> None:
    yaml_path = PROJECT_ROOT / "data_detection.yaml"
    id_to_name = load_class_mapping(yaml_path)
    all_classes = set(id_to_name.values())
    required_classes = {
        cls_name
        for cls_name, rule in MANDATORY_DECLARATIONS.items()
        if rule.get("mandatory", False) and cls_name != "COUNTRY_OF_ORIGIN"
    }

    images_dir = images_dir if images_dir is not None else (PROJECT_ROOT / "data" / "detection_dataset" / "test" / "images")
    labels_dir = images_dir.parent / "labels"
    truth_map = load_ground_truth_csv(truth_csv) if truth_csv is not None else None
    out_dir = out_dir if out_dir is not None else (PROJECT_ROOT / "runs" / "ablation")

    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if limit is not None:
        image_paths = image_paths[:limit]

    if not image_paths:
        raise FileNotFoundError(f"No test images found in {images_dir}")

    detector = PackageDeclarationDetector(YOLO_MODEL_PATH)
    ocr = OCREngine()
    _ = ocr.reader  # warm up EasyOCR before timing per-image inference
    compliance_engine = ComplianceEngine()

    per_image_rows: List[dict] = []
    agg = {
        mode: {
            "tp_9": 0, "fp_9": 0, "fn_9": 0,
            "tp_6": 0, "fp_6": 0, "fn_6": 0,
            "times": [],
            "statuses": {"COMPLIANT": 0, "NON_COMPLIANT": 0, "UNSURE": 0},
            "status_matches": 0,
        }
        for mode in MODES
    }
    gt_status_counts = {"COMPLIANT": 0, "NON_COMPLIANT": 0}
    det_agg = {"tp_9": 0, "fn_9": 0, "tp_6": 0, "fn_6": 0}

    for idx, img_path in enumerate(image_paths, start=1):
        print(f"[{idx}/{len(image_paths)}] Processing {img_path.name}...")
        img_bgr = load_image(img_path)
        if img_bgr is None:
            raise RuntimeError(f"Could not load image: {img_path}")

        if truth_map is not None:
            gt_classes = truth_map.get(img_path.name, set())
        else:
            label_path = labels_dir / f"{img_path.stem}.txt"
            gt_classes = load_ground_truth(label_path, id_to_name)
        gt_status = "COMPLIANT" if required_classes.issubset(gt_classes) else "NON_COMPLIANT"
        gt_status_counts[gt_status] += 1

        # 1. Run YOLO + cropped-region OCR ONCE (quality gate bypassed)
        t0 = time.perf_counter()
        detections = detector.detect(img_bgr)
        yolo_boxed = {d["class_name"] for d in detections if d.get("class_name")}
        det_tp9, _, det_fn9 = compute_counts(yolo_boxed, gt_classes, all_classes)
        det_tp6, _, det_fn6 = compute_counts(yolo_boxed, gt_classes, required_classes)
        det_agg["tp_9"] += det_tp9
        det_agg["fn_9"] += det_fn9
        det_agg["tp_6"] += det_tp6
        det_agg["fn_6"] += det_fn6
        yolo_declarations_text: Dict[str, str] = {}
        enhanced_detections: List[dict] = []

        for item in detections:
            c_name = item["class_name"]
            cropped = crop_bbox(img_bgr, item["bbox"])
            try:
                text = ocr.extract_text(cropped)
            except Exception as exc:
                text = f"[OCR Skipped: {exc}]"

            det_copy = dict(item)
            det_copy["extracted_text"] = text
            enhanced_detections.append(det_copy)
            if c_name not in yolo_declarations_text:
                yolo_declarations_text[c_name] = text
            else:
                yolo_declarations_text[c_name] += f" | {text}"
        yolo_ocr_elapsed = time.perf_counter() - t0

        # 2. Force full-image OCR ONCE
        t1 = time.perf_counter()
        full_text = ocr.extract_full_image(img_bgr)
        full_ocr_elapsed = time.perf_counter() - t1

        # 3. Evaluate all three modes from the cached outputs (no category)
        t_eval = time.perf_counter()
        yolo_found, yolo_status = evaluate_yolo_only(
            compliance_engine, enhanced_detections, yolo_declarations_text, required_classes
        )
        yolo_time = yolo_ocr_elapsed + (time.perf_counter() - t_eval)

        t_eval = time.perf_counter()
        fb_report = compliance_engine.evaluate([], {"FULL_IMAGE": full_text}, category=None)
        fb_found = {d["class_name"] for d in fb_report["declarations"] if d["is_valid"] is True}
        fb_status = fb_report["status"]
        fb_time = full_ocr_elapsed + (time.perf_counter() - t_eval)

        t_eval = time.perf_counter()
        hybrid_text = dict(yolo_declarations_text)
        hybrid_text["FULL_IMAGE"] = full_text
        hyb_report = compliance_engine.evaluate(enhanced_detections, hybrid_text, category=None)
        hyb_found = {d["class_name"] for d in hyb_report["declarations"] if d["is_valid"] is True}
        hyb_status = hyb_report["status"]
        hyb_time = yolo_ocr_elapsed + full_ocr_elapsed + (time.perf_counter() - t_eval)

        mode_outputs = {
            "yolo_only": (yolo_found, yolo_status, yolo_time),
            "fallback_only": (fb_found, fb_status, fb_time),
            "hybrid": (hyb_found, hyb_status, hyb_time),
        }

        row = {
            "image": img_path.name,
            "gt_status": gt_status,
            "gt_classes": ";".join(sorted(gt_classes)),
        }

        for mode in MODES:
            found, status, elapsed = mode_outputs[mode]
            tp9, fp9, fn9 = compute_counts(found, gt_classes, all_classes)
            tp6, fp6, fn6 = compute_counts(found, gt_classes, required_classes)

            agg[mode]["tp_9"] += tp9
            agg[mode]["fp_9"] += fp9
            agg[mode]["fn_9"] += fn9
            agg[mode]["tp_6"] += tp6
            agg[mode]["fp_6"] += fp6
            agg[mode]["fn_6"] += fn6
            agg[mode]["times"].append(elapsed)
            agg[mode]["statuses"][status] = agg[mode]["statuses"].get(status, 0) + 1
            if status == gt_status:
                agg[mode]["status_matches"] += 1

            row[f"{mode}_status"] = status
            row[f"{mode}_time_s"] = round(elapsed, 3)
            row[f"{mode}_found"] = ";".join(sorted(found))
            row[f"{mode}_tp_9"] = tp9
            row[f"{mode}_fp_9"] = fp9
            row[f"{mode}_fn_9"] = fn9
            row[f"{mode}_tp_6"] = tp6
            row[f"{mode}_fp_6"] = fp6
            row[f"{mode}_fn_6"] = fn6

        per_image_rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ablation_per_image.csv"
    md_path = out_dir / "ablation_summary.md"

    fieldnames = list(per_image_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_image_rows)

    n_images = len(per_image_rows)
    lines = [
        "# LabelGuard AI - Ablation Summary",
        "",
        f"- **Images evaluated**: {n_images}",
        f"- **Ground-truth status**: COMPLIANT={gt_status_counts['COMPLIANT']}, NON_COMPLIANT={gt_status_counts['NON_COMPLIANT']}",
        "",
        "## All 9 Classes",
        "",
        "| Mode | TP | FP | FN | Precision | Recall | F1 | Mean s/img |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for mode in MODES:
        m = agg[mode]
        p, r, f1 = prf1(m["tp_9"], m["fp_9"], m["fn_9"])
        mean_t = sum(m["times"]) / n_images
        lines.append(
            f"| {mode} | {m['tp_9']} | {m['fp_9']} | {m['fn_9']} | "
            f"{p:.4f} | {r:.4f} | {f1:.4f} | {mean_t:.3f} |"
        )

    _, det_r9, _ = prf1(det_agg["tp_9"], 0, det_agg["fn_9"])
    lines.extend([
        "",
        f"- **Detector-only class recall**: {det_r9:.4f} (TP={det_agg['tp_9']}, FN={det_agg['fn_9']})",
        "",
        "## 6 Required Classes",
        "",
        "| Mode | TP | FP | FN | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for mode in MODES:
        m = agg[mode]
        p, r, f1 = prf1(m["tp_6"], m["fp_6"], m["fn_6"])
        lines.append(
            f"| {mode} | {m['tp_6']} | {m['fp_6']} | {m['fn_6']} | "
            f"{p:.4f} | {r:.4f} | {f1:.4f} |"
        )

    _, det_r6, _ = prf1(det_agg["tp_6"], 0, det_agg["fn_6"])
    lines.extend([
        "",
        f"- **Detector-only class recall**: {det_r6:.4f} (TP={det_agg['tp_6']}, FN={det_agg['fn_6']})",
        "",
        "## Compliance Status Comparison (vs Ground Truth)",
        "",
        "| Mode | COMPLIANT | NON_COMPLIANT | UNSURE | Exact Match vs GT |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])

    for mode in MODES:
        m = agg[mode]
        st = m["statuses"]
        acc = m["status_matches"] / n_images
        lines.append(
            f"| {mode} | {st['COMPLIANT']} | {st['NON_COMPLIANT']} | {st['UNSURE']} | "
            f"{m['status_matches']}/{n_images} ({acc:.1%}) |"
        )

    summary_text = "\n".join(lines) + "\n"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LabelGuard AI ablation study.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit evaluation to the first N test images.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Directory containing evaluation images.",
    )
    parser.add_argument(
        "--truth-csv",
        type=Path,
        default=None,
        help="CSV file with columns 'image' and 'classes' (semicolon-separated).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "ablation",
        help="Output directory for ablation results (default: runs/ablation).",
    )
    args = parser.parse_args()
    run_ablation(
        limit=args.limit,
        images_dir=args.images_dir,
        truth_csv=args.truth_csv,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
