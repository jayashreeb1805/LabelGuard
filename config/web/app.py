"""
LabelGuard AI - Flask Web Application
Provides interactive web dashboard, packaging image upload, automated compliance audit,
and SQLite history logging.
"""

import os
import sys
import time
from pathlib import Path
from werkzeug.utils import secure_filename
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_from_directory

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config.config as _app_config
from config.config import (
    ALLOWED_EXTENSIONS,
    CATEGORY_RULES,
    CLASS_NAMES,
    FLASK_DEBUG,
    FLASK_HOST,
    FLASK_PORT,
    MANDATORY_DECLARATIONS,
    SKIP_FALLBACK_WHEN_VERIFIED,
    UPLOADS_DIR,
    YOLO_MODEL_PATH,
)
from src.database.db import init_db, save_scan, get_all_scans, get_scan_details
from src.core.detector import PackageDeclarationDetector
from src.core.ocr_engine import OCREngine
from src.core.compliance_engine import ComplianceEngine
from src.utils.image_utils import load_image, save_image, crop_bbox, draw_detections, check_image_quality

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = os.urandom(24)

# Initialize database on startup
init_db()

# Lazy singletons for AI models
detector = None
ocr_engine = OCREngine()
_ = ocr_engine.reader
compliance_engine = ComplianceEngine()


def get_detector():
    global detector
    if detector is None:
        detector = PackageDeclarationDetector(YOLO_MODEL_PATH)
    return detector


def get_ocr_engine():
    return ocr_engine


def is_allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _attach_declaration_counts(scan: dict) -> None:
    """Attach mandatory_present and mandatory_total counts to a scan record."""
    category = scan.get("category")
    if category and category in CATEGORY_RULES:
        total = len(CATEGORY_RULES[category])
    else:
        total = sum(
            1
            for k, rule in MANDATORY_DECLARATIONS.items()
            if rule.get("mandatory", False) and k != "COUNTRY_OF_ORIGIN"
        )
    score = float(scan.get("compliance_score") or 0.0)
    scan["mandatory_present"] = round((score / 100.0) * total) if total else 0
    scan["mandatory_total"] = total


@app.route("/")
def index():
    model_ready = YOLO_MODEL_PATH.exists()
    return render_template(
        "index.html",
        model_ready=model_ready,
        mandatory_rules=MANDATORY_DECLARATIONS,
        classes=CLASS_NAMES,
        categories=list(CATEGORY_RULES.keys()),
    )


@app.route("/scan", methods=["POST"])
def scan_product():
    if "file" not in request.files:
        flash("No file part selected", "danger")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        flash("No image selected for scanning", "warning")
        return redirect(url_for("index"))

    if not is_allowed_file(file.filename):
        flash(f"Unsupported file format. Please upload: {', '.join(ALLOWED_EXTENSIONS)}", "danger")
        return redirect(url_for("index"))

    # Check model readiness
    det = get_detector()
    if not det.is_model_ready():
        flash(
            "Trained YOLO model weights ('models/best.pt') were not found. "
            "Please train the model first by running: python scripts/train_yolo.py",
            "warning",
        )
        return redirect(url_for("index"))

    # Save uploaded file
    filename = secure_filename(file.filename)
    unique_name = f"{Path(filename).stem}_{os.urandom(4).hex()}{Path(filename).suffix}"
    upload_path = UPLOADS_DIR / unique_name
    file.save(str(upload_path))

    # Load image for processing
    img_bgr = load_image(upload_path)
    if img_bgr is None:
        flash("Could not read uploaded image.", "danger")
        return redirect(url_for("index"))

    quality = check_image_quality(img_bgr)
    if not quality["ok"]:
        flash(f"Please retake the photo: {', '.join(quality['reasons'])}", "warning")
        return redirect(url_for("index"))

    scan_start = time.perf_counter()

    # 1. Run YOLOv8 Detector
    try:
        detections = det.detect(img_bgr)
    except Exception as e:
        flash(f"Error during object detection: {e}", "danger")
        return redirect(url_for("index"))

    # 2. Run OCR on detected bounding boxes
    ocr = ocr_engine
    declarations_text = {}
    enhanced_detections = []

    for item in detections:
        c_name = item["class_name"]
        bbox = item["bbox"]
        cropped = crop_bbox(img_bgr, bbox)

        text = ""
        try:
            text = ocr.extract_text(cropped)
        except Exception as e:
            text = f"[OCR Skipped: {e}]"

        item["extracted_text"] = text
        enhanced_detections.append(item)
        if c_name not in declarations_text:
            declarations_text[c_name] = text
        else:
            declarations_text[c_name] += f" | {text}"

    # 3. Evaluate Compliance via Rules Engine
    category = (request.form.get("category") or "").strip() or None
    skip_when_verified = bool(
        SKIP_FALLBACK_WHEN_VERIFIED and _app_config.SKIP_FALLBACK_WHEN_VERIFIED
    )
    fallback_used = False

    if skip_when_verified:
        report = compliance_engine.evaluate(enhanced_detections, declarations_text, category=category)
        needs_fallback = bool(
            report.get("missing_mandatory") or report.get("unverified_mandatory")
        )
    else:
        needs_fallback = True

    if needs_fallback:
        full_text = ocr.extract_full_image(img_bgr)
        print("[OCR] Full image text:", repr(full_text[:1500]))
        declarations_text["FULL_IMAGE"] = full_text
        report = compliance_engine.evaluate(enhanced_detections, declarations_text, category=category)
        fallback_used = True

    # 4. Generate annotated image with bounding boxes
    annotated_img = draw_detections(img_bgr, enhanced_detections)
    annotated_filename = f"annotated_{unique_name}"
    annotated_path = UPLOADS_DIR / annotated_filename
    save_image(annotated_img, annotated_path)

    # 5. Save audit record to SQLite database
    yolo_conf_map = {item["class_name"]: item.get("confidence", 0.0) for item in enhanced_detections}
    yolo_bbox_map = {item["class_name"]: item.get("bbox", []) for item in enhanced_detections}

    saved_declarations = []
    for d in report.get("declarations", []):
        if d.get("is_valid") is True or d.get("is_detected"):
            c_name = d["class_name"]
            is_text = bool(d.get("found_in_text"))
            matched_text = d.get("matched_text", "")
            saved_declarations.append({
                "class_name": c_name,
                "confidence": yolo_conf_map.get(c_name, 1.0 if d.get("is_valid") is True else 0.0),
                "bbox": yolo_bbox_map.get(c_name, []),
                "extracted_text": d.get("extracted_text") or d.get("remarks", ""),
                "is_valid": d.get("is_valid", True),
                "found_in_text": is_text,
                "notes": (
                    f"found_in_text:{matched_text}"
                    if is_text and matched_text
                    else ("found_in_text" if is_text else "yolo")
                ),
            })

    scan_id = save_scan(
        filename=filename,
        image_path=str(upload_path),
        annotated_image_path=str(annotated_path),
        status=report["status"],
        compliance_score=report["compliance_score"],
        missing_mandatory=report["missing_mandatory"],
        declarations=saved_declarations,
        category=category,
        inconsistencies=report.get("inconsistencies", []),
    )

    scan_elapsed = time.perf_counter() - scan_start
    print(f"Scan time: {scan_elapsed:.2f} s (fallback used: {'yes' if fallback_used else 'no'})")

    return redirect(url_for("view_report", scan_id=scan_id))


@app.route("/report/<int:scan_id>")
def view_report(scan_id: int):
    details = get_scan_details(scan_id)
    if not details:
        flash("Scan report not found.", "warning")
        return redirect(url_for("index"))

    _attach_declaration_counts(details)
    for dec in details.get("declarations", []):
        notes = dec.get("notes") or ""
        is_text = (
            notes == "found_in_text"
            or notes.startswith("found_in_text:")
            or bool(dec.get("found_in_text", False))
        )
        dec["found_in_text"] = is_text
        if notes.startswith("found_in_text:"):
            snippet = notes[len("found_in_text:"):].strip()
            if snippet:
                dec["extracted_text"] = snippet

    return render_template(
        "report.html",
        scan=details,
        mandatory_rules=MANDATORY_DECLARATIONS,
    )


@app.route("/history")
def history():
    scans = get_all_scans(limit=100)
    for scan in scans:
        _attach_declaration_counts(scan)
    return render_template("history.html", scans=scans)


@app.route("/uploads/<filename>")
def serve_upload(filename: str):
    return send_from_directory(str(UPLOADS_DIR), filename)


@app.route("/api/health")
def api_health():
    return jsonify(
        {
            "status": "online",
            "model_trained": YOLO_MODEL_PATH.exists(),
            "model_path": str(YOLO_MODEL_PATH),
            "total_classes": len(CLASS_NAMES),
            "classes": CLASS_NAMES,
        }
    )


if __name__ == "__main__":
       app.run(host="127.0.0.1", port=5001, debug=True, use_reloader=False)

