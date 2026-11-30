from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.compliance_engine import ComplianceEngine
from src.core.ocr_engine import OCREngine

with patch.object(OCREngine, "reader", new=SimpleNamespace(readtext=lambda *a, **kw: [])):
    import web.app as web_app


def test_mfg_date_snippet_returned():
    engine = ComplianceEngine()
    ok, remarks, snippet = engine._search_full_text(
        "MANUFACTURING_DATE",
        "SOME HEADER TEXT MFG DATE: 12 AUG 2025 MORE TEXT",
    )
    assert ok is True, remarks
    assert "MFG DATE: 12 AUG 2025" in snippet, snippet
    assert len(snippet) <= 60, len(snippet)


def test_na_confidence_for_text_found_row():
    fake_details = {
        "id": 1,
        "filename": "label.png",
        "created_at": "2026-11-30 00:00:00",
        "category": None,
        "status": "UNSURE",
        "compliance_score": 100.0,
        "missing_mandatory": [],
        "inconsistencies": [
            {
                "rule": "UNIT_SALE_PRICE_MISMATCH",
                "message": "Unit sale price Rs. 5.00 per g, but MRP / net quantity gives about Rs. 0.30 per g.",
            }
        ],
        "annotated_image_path": "",
        "declarations": [
            {
                "class_name": "MANUFACTURING_DATE",
                "confidence": 1.0,
                "bbox_coords": [],
                "extracted_text": "Manufacturing/packing date found in the label text.",
                "is_valid": 1,
                "notes": "found_in_text:MFG DATE: 12 AUG 2025",
            },
            {
                "class_name": "MRP_BLOCK",
                "confidence": 0.885,
                "bbox_coords": [10, 10, 50, 50],
                "extracted_text": "MRP Rs. 100",
                "is_valid": 1,
                "notes": "yolo",
            },
        ],
    }

    client = web_app.app.test_client()
    with patch.object(web_app, "get_scan_details", return_value=fake_details):
        resp = client.get("/report/1")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)

    assert "Declarations present: 6/6 (100.0%) · 1 consistency warning(s)" in html
    assert "N/A (text match)" in html
    assert "100.0%</td>" not in html
    assert "88.5%" in html
    assert "MFG DATE: 12 AUG 2025" in html


def test_old_style_row_without_snippet_renders():
    fake_details = {
        "id": 2,
        "filename": "old_label.png",
        "created_at": "2026-10-01 00:00:00",
        "category": None,
        "status": "COMPLIANT",
        "compliance_score": 100.0,
        "missing_mandatory": [],
        "inconsistencies": [],
        "annotated_image_path": "",
        "declarations": [
            {
                "class_name": "MANUFACTURING_DATE",
                "confidence": 1.0,
                "bbox_coords": [],
                "extracted_text": "Manufacturing/packing date found in the label text.",
                "is_valid": 1,
                "notes": "found_in_text",
            }
        ],
    }

    client = web_app.app.test_client()
    with patch.object(web_app, "get_scan_details", return_value=fake_details):
        resp = client.get("/report/2")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)

    assert "N/A (text match)" in html
    assert "Manufacturing/packing date found in the label text." in html


def test_history_unsure_progress_and_missing_warning():
    fake_scans = [
        {
            "id": 10,
            "filename": "unsure_one.png",
            "created_at": "2026-11-30 00:00:00",
            "category": None,
            "status": "UNSURE",
            "compliance_score": 100.0,
            "missing_mandatory": [],
            "inconsistencies": [
                {"rule": "UNIT_SALE_PRICE_MISMATCH", "message": "Unit sale price mismatch."}
            ],
        },
        {
            "id": 11,
            "filename": "unsure_two.png",
            "created_at": "2026-11-30 00:01:00",
            "category": None,
            "status": "UNSURE",
            "compliance_score": 100.0,
            "missing_mandatory": [],
            "inconsistencies": [
                {"rule": "DATE_ORDER", "message": "EXP before MFG."},
                {"rule": "LEGAL_QUANTITY_UNIT", "message": "Invalid unit."},
            ],
        },
        {
            "id": 12,
            "filename": "compliant.png",
            "created_at": "2026-11-30 00:02:00",
            "category": None,
            "status": "COMPLIANT",
            "compliance_score": 100.0,
            "missing_mandatory": [],
            "inconsistencies": [],
        },
        {
            "id": 13,
            "filename": "non_compliant.png",
            "created_at": "2026-11-30 00:03:00",
            "category": None,
            "status": "NON_COMPLIANT",
            "compliance_score": 90.0,
            "missing_mandatory": ["MRP_BLOCK"],
            "inconsistencies": [],
        },
    ]

    client = web_app.app.test_client()
    with patch.object(web_app, "get_all_scans", return_value=fake_scans):
        resp = client.get("/history")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)

    # Progress bars coloured by status, not percentage
    assert html.count("progress-bar bg-warning") == 2
    assert html.count("progress-bar bg-success") == 1
    assert html.count("progress-bar bg-danger") == 1

    # Missing column shows Check: <short warning> (+N more) when no missing items
    assert "Check: UNIT_SALE_PRICE_MISMATCH" in html
    assert "Check: DATE_ORDER (+1 more)" in html
    assert "Missing: MRP_BLOCK" in html


def test_batch_status_missing_warning_logic():
    job_id = "dispjob1"
    with web_app._batch_lock:
        web_app.BATCH_JOBS[job_id] = {
            "total": 1,
            "done": 1,
            "category": None,
            "results": [],
        }
    try:
        client = web_app.app.test_client()
        resp = client.get(f"/batch/{job_id}")
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "formatShortWarning" in html
        assert "Check: ${escapeHtml(shortW)}${moreSuffix}" in html
    finally:
        with web_app._batch_lock:
            web_app.BATCH_JOBS.pop(job_id, None)


if __name__ == "__main__":
    tests = [
        test_mfg_date_snippet_returned,
        test_na_confidence_for_text_found_row,
        test_old_style_row_without_snippet_renders,
        test_history_unsure_progress_and_missing_warning,
        test_batch_status_missing_warning_logic,
    ]
    for fn in tests:
        fn()
    print(f"Passed {len(tests)}/{len(tests)} display tests.")
