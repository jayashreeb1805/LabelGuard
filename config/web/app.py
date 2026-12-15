"""
LabelGuard AI - Flask Web Application
Provides interactive web dashboard, packaging image upload, automated compliance audit,
and SQLite history logging.
"""

import json
import logging
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from werkzeug.utils import secure_filename
from flask import Flask, Response, render_template, request, redirect, url_for, flash, jsonify, send_from_directory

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
    LOGS_DIR,
    MANDATORY_DECLARATIONS,
    SKIP_FALLBACK_WHEN_VERIFIED,
    UPLOADS_DIR,
    YOLO_MODEL_PATH,
)
from src.database.db import init_db, save_scan, get_all_scans, get_scan_details, get_db_connection
from src.core.detector import PackageDeclarationDetector
from src.core.ocr_engine import OCREngine
from src.core.compliance_engine import ComplianceEngine
from src.utils.image_utils import load_image, save_image, crop_bbox, draw_detections, check_image_quality
from src.utils.export import rows_to_csv
from src.utils.model_info import get_model_version

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(24)

# Ensure runtime directories and database exist on startup
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
init_db()


def _get_scan_logger() -> logging.Logger:
    """Return the structured JSONL logger bound to LOGS_DIR / 'scans.jsonl'."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = (LOGS_DIR / "scans.jsonl").resolve()
    logger = logging.getLogger("labelguard.scans")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        current = getattr(logger.handlers[0], "baseFilename", None)
        if current == str(log_path):
            return logger
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    return logger


def _log_scan_event(
    *,
    filename: str,
    model_version: str,
    status: str,
    score: float,
    scan_time_s: float,
    fallback_used: bool,
    rejected: bool,
) -> None:
    """Write one structured JSON line per scan to logs/scans.jsonl."""
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": filename,
        "model_version": model_version,
        "status": status,
        "score": score,
        "scan_time_s": round(float(scan_time_s), 4),
        "fallback_used": bool(fallback_used),
        "rejected": bool(rejected),
    }
    _get_scan_logger().info(json.dumps(payload))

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


# Batch job state: job_id -> {"total": int, "done": int, "results": list}
BATCH_JOBS = {}
_batch_lock = threading.Lock()

_RISK_ORDER = {
    "REJECTED": 0,
    "NON_COMPLIANT": 1,
    "UNSURE": 2,
    "PARTIAL": 2,
    "COMPLIANT": 3,
}


def _risk_sort_key(result: dict) -> int:
    if result.get("rejected"):
        return 0
    return _RISK_ORDER.get(result.get("status", ""), 4)


def process_image(path, category=None, original_filename=None) -> dict:
    """Run quality gate, detection, OCR, compliance check, annotation, and DB save on one image."""
    image_path = Path(path)
    filename = original_filename or image_path.name
    category = (category or "").strip() or None
    model_version = get_model_version()

    img_bgr = load_image(image_path)
    if img_bgr is None:
        _log_scan_event(
            filename=filename,
            model_version=model_version,
            status="REJECTED",
            score=0.0,
            scan_time_s=0.0,
            fallback_used=False,
            rejected=True,
        )
        return {
            "filename": filename,
            "rejected": True,
            "reasons": ["Could not read uploaded image."],
            "error": "Could not read uploaded image.",
            "status": "REJECTED",
            "score": 0.0,
            "missing_items": [],
            "inconsistencies": [],
            "scan_time": 0.0,
            "scan_id": None,
            "mandatory_present": 0,
            "mandatory_total": 0,
        }

    quality = check_image_quality(img_bgr)
    if not quality["ok"]:
        _log_scan_event(
            filename=filename,
            model_version=model_version,
            status="REJECTED",
            score=0.0,
            scan_time_s=0.0,
            fallback_used=False,
            rejected=True,
        )
        return {
            "filename": filename,
            "rejected": True,
            "reasons": list(quality["reasons"]),
            "status": "REJECTED",
            "score": 0.0,
            "missing_items": [],
            "inconsistencies": [],
            "scan_time": 0.0,
            "scan_id": None,
            "mandatory_present": 0,
            "mandatory_total": 0,
        }

    scan_start = time.perf_counter()

    # 1. Run YOLOv8 Detector
    det = get_detector()
    try:
        detections = det.detect(img_bgr)
    except Exception as e:
        _log_scan_event(
            filename=filename,
            model_version=model_version,
            status="REJECTED",
            score=0.0,
            scan_time_s=0.0,
            fallback_used=False,
            rejected=True,
        )
        return {
            "filename": filename,
            "rejected": True,
            "reasons": [f"Error during object detection: {e}"],
            "error": f"Error during object detection: {e}",
            "status": "REJECTED",
            "score": 0.0,
            "missing_items": [],
            "inconsistencies": [],
            "scan_time": 0.0,
            "scan_id": None,
            "mandatory_present": 0,
            "mandatory_total": 0,
        }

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
    annotated_filename = f"annotated_{image_path.name}"
    annotated_path = UPLOADS_DIR / annotated_filename
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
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
        image_path=str(image_path),
        annotated_image_path=str(annotated_path),
        status=report["status"],
        compliance_score=report["compliance_score"],
        missing_mandatory=report["missing_mandatory"],
        declarations=saved_declarations,
        category=category,
        inconsistencies=report.get("inconsistencies", []),
        model_version=model_version,
    )

    scan_elapsed = time.perf_counter() - scan_start
    print(f"Scan time: {scan_elapsed:.2f} s (fallback used: {'yes' if fallback_used else 'no'})")
    _log_scan_event(
        filename=filename,
        model_version=model_version,
        status=report["status"],
        score=report["compliance_score"],
        scan_time_s=scan_elapsed,
        fallback_used=fallback_used,
        rejected=False,
    )

    counts = {"category": category, "compliance_score": report["compliance_score"]}
    _attach_declaration_counts(counts)

    return {
        "filename": filename,
        "rejected": False,
        "reasons": [],
        "status": report["status"],
        "score": report["compliance_score"],
        "missing_items": report["missing_mandatory"],
        "inconsistencies": report.get("inconsistencies", []),
        "scan_time": round(scan_elapsed, 2),
        "scan_id": scan_id,
        "mandatory_present": counts["mandatory_present"],
        "mandatory_total": counts["mandatory_total"],
    }


def _run_batch_job(job_id: str, file_items: list, category: str | None) -> None:
    """Process batch images sequentially in a single background thread."""
    for upload_path, original_filename in file_items:
        result = process_image(upload_path, category=category, original_filename=original_filename)
        result.setdefault("scanned_at", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
        with _batch_lock:
            job = BATCH_JOBS.get(job_id)
            if job is not None:
                job["results"].append(result)
                job["done"] += 1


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
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    file.save(str(upload_path))

    category = (request.form.get("category") or "").strip() or None
    result = process_image(upload_path, category=category, original_filename=filename)

    if result.get("error"):
        flash(result["error"], "danger")
        return redirect(url_for("index"))

    if result.get("rejected"):
        flash(f"Please retake the photo: {', '.join(result['reasons'])}", "warning")
        return redirect(url_for("index"))

    return redirect(url_for("view_report", scan_id=result["scan_id"]))


@app.route("/batch", methods=["GET", "POST"])
def batch():
    if request.method == "GET":
        return render_template(
            "batch.html",
            model_ready=YOLO_MODEL_PATH.exists(),
            categories=list(CATEGORY_RULES.keys()),
        )

    files = request.files.getlist("files")
    valid_files = [f for f in files if f and f.filename and is_allowed_file(f.filename)]
    if not valid_files:
        flash(f"Please select at least one valid image ({', '.join(ALLOWED_EXTENSIONS)}).", "warning")
        return redirect(url_for("batch"))

    det = get_detector()
    if not det.is_model_ready():
        flash(
            "Trained YOLO model weights ('models/best.pt') were not found. "
            "Please train the model first by running: python scripts/train_yolo.py",
            "warning",
        )
        return redirect(url_for("batch"))

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    saved_items = []
    for f in valid_files:
        filename = secure_filename(f.filename)
        unique_name = f"{Path(filename).stem}_{os.urandom(4).hex()}{Path(filename).suffix}"
        upload_path = UPLOADS_DIR / unique_name
        f.save(str(upload_path))
        saved_items.append((upload_path, filename))

    category = (request.form.get("category") or "").strip() or None
    job_id = uuid.uuid4().hex[:12]

    with _batch_lock:
        BATCH_JOBS[job_id] = {
            "total": len(saved_items),
            "done": 0,
            "category": category,
            "results": [],
        }

    thread = threading.Thread(
        target=_run_batch_job,
        args=(job_id, saved_items, category),
        daemon=True,
    )
    thread.start()

    return redirect(url_for("batch_status_page", job_id=job_id))


@app.route("/batch/<job_id>")
def batch_status_page(job_id: str):
    with _batch_lock:
        job = BATCH_JOBS.get(job_id)
    if job is None:
        flash("Batch job not found.", "warning")
        return redirect(url_for("batch"))
    return render_template("batch_status.html", job_id=job_id, total=job["total"])


@app.route("/batch/<job_id>/status")
def batch_status_api(job_id: str):
    with _batch_lock:
        job = BATCH_JOBS.get(job_id)
        if job is None:
            return jsonify({"error": "Job not found"}), 404
        sorted_results = sorted(job["results"], key=_risk_sort_key)
        payload = {
            "total": job["total"],
            "done": job["done"],
            "results": sorted_results,
        }
    return jsonify(payload)


def _csv_download_response(csv_text: str, filename: str) -> Response:
    return Response(
        csv_text,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.route("/batch/<job_id>/export.csv")
def batch_export_csv(job_id: str):
    with _batch_lock:
        job = BATCH_JOBS.get(job_id)
        if job is None:
            return jsonify({"error": "Job not found"}), 404
        sorted_results = sorted(job["results"], key=_risk_sort_key)
        job_category = job.get("category") or ""

    export_rows = []
    for res in sorted_results:
        is_rejected = bool(res.get("rejected"))
        if is_rejected:
            decl_present = ""
            warnings = res.get("reasons", [])
            status = "REJECTED"
        else:
            decl_present = f"{res.get('mandatory_present', 0)}/{res.get('mandatory_total', 0)}"
            warnings = res.get("inconsistencies", [])
            status = res.get("status", "")

        export_rows.append({
            "scan_id": res.get("scan_id"),
            "filename": res.get("filename", ""),
            "status": status,
            "score": res.get("score", ""),
            "declarations_present": decl_present,
            "missing_items": res.get("missing_items", []),
            "warnings": warnings,
            "scan_time": res.get("scan_time", ""),
            "category": res.get("category") or job_category,
            "scanned_at": res.get("scanned_at", ""),
        })

    return _csv_download_response(rows_to_csv(export_rows), f"labelguard_batch_{job_id}.csv")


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


@app.route("/history/export.csv")
def history_export_csv():
    scans = get_all_scans(limit=None)
    export_rows = []
    for scan in scans:
        _attach_declaration_counts(scan)
        export_rows.append({
            "scan_id": scan.get("id"),
            "filename": scan.get("filename", ""),
            "status": scan.get("status", ""),
            "score": scan.get("compliance_score", ""),
            "declarations_present": f"{scan['mandatory_present']}/{scan['mandatory_total']}",
            "missing_items": scan.get("missing_mandatory", []),
            "warnings": scan.get("inconsistencies", []),
            "scan_time": "",
            "category": scan.get("category") or "",
            "scanned_at": scan.get("created_at", ""),
        })
    return _csv_download_response(rows_to_csv(export_rows), "labelguard_history.csv")


@app.route("/uploads/<filename>")
def serve_upload(filename: str):
    return send_from_directory(str(UPLOADS_DIR), filename)


@app.route("/health")
def health():
    db_ok = False
    try:
        conn = get_db_connection()
        conn.execute("SELECT 1")
        conn.close()
        db_ok = True
    except Exception:
        db_ok = False

    return jsonify(
        {
            "status": "ok" if db_ok else "degraded",
            "model_version": get_model_version(),
            "db_ok": db_ok,
        }
    )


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
    port = int(os.environ.get("PORT", FLASK_PORT))
    debug = os.environ.get("FLASK_DEBUG", str(FLASK_DEBUG)).lower() in ("1", "true", "yes")
    app.run(host=FLASK_HOST, port=port, debug=debug, use_reloader=False)

