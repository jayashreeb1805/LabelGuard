import csv
import io
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.ocr_engine import OCREngine
from src.utils.export import CSV_COLUMNS, rows_to_csv

with patch.object(OCREngine, "reader", new=SimpleNamespace(readtext=lambda *a, **kw: [])):
    import web.app as web_app


def _parse_csv(csv_text: str):
    assert csv_text.startswith("\ufeff")
    reader = csv.reader(io.StringIO(csv_text.lstrip("\ufeff")))
    return list(reader)


def test_bom_and_header_row():
    csv_text = rows_to_csv([])
    assert csv_text.startswith("\ufeff")
    assert csv_text.encode("utf-8").startswith(b"\xef\xbb\xbf")
    rows = _parse_csv(csv_text)
    assert rows == [CSV_COLUMNS]
    assert "presence_score" in CSV_COLUMNS
    assert "score" not in CSV_COLUMNS


def test_row_with_missing_item_and_warnings():
    csv_text = rows_to_csv([
        {
            "scan_id": 42,
            "filename": "chips.jpg",
            "status": "NON_COMPLIANT",
            "score": 75.0,
            "declarations_present": "6/8",
            "missing_items": ["NET_QUANTITY", "MRP_BLOCK"],
            "warnings": [{"rule": "DATE_MISMATCH", "message": "EXP before MFG"}],
            "scan_time": 1.25,
            "category": "Food",
            "scanned_at": "2026-11-30 12:00:00",
        }
    ])
    rows = _parse_csv(csv_text)
    assert len(rows) == 2
    assert rows[0] == CSV_COLUMNS
    assert rows[1] == [
        "42",
        "chips.jpg",
        "NON_COMPLIANT",
        "75.0",
        "6 of 8",
        "NET_QUANTITY; MRP_BLOCK",
        "EXP before MFG",
        "1.25",
        "Food",
        "2026-11-30 12:00:00",
    ]


def test_csv_injection_prefix():
    csv_text = rows_to_csv([
        {"scan_id": 1, "filename": "=CMD|'/C calc'!A0", "status": "COMPLIANT"},
        {"scan_id": 2, "filename": "+SUM(A1:A2)", "status": "COMPLIANT"},
        {"scan_id": 3, "filename": "-1+1", "status": "COMPLIANT"},
        {"scan_id": 4, "filename": "@SUM(1,2)", "status": "COMPLIANT"},
    ])
    rows = _parse_csv(csv_text)
    assert rows[1][1] == "'=CMD|'/C calc'!A0"
    assert rows[2][1] == "'+SUM(A1:A2)"
    assert rows[3][1] == "'-1+1"
    assert rows[4][1] == "'@SUM(1,2)"


def test_batch_export_route_risk_order_rejected_and_404():
    client = web_app.app.test_client()
    assert client.get("/batch/nonexistent/export.csv").status_code == 404

    job_id = "testjob123"
    with web_app._batch_lock:
        web_app.BATCH_JOBS[job_id] = {
            "total": 2,
            "done": 2,
            "category": "Food",
            "results": [
                {
                    "filename": "ok.jpg",
                    "rejected": False,
                    "reasons": [],
                    "status": "COMPLIANT",
                    "score": 100.0,
                    "missing_items": [],
                    "inconsistencies": [],
                    "scan_time": 0.85,
                    "scan_id": 10,
                    "mandatory_present": 8,
                    "mandatory_total": 8,
                },
                {
                    "filename": "blurry.jpg",
                    "rejected": True,
                    "reasons": ["Image too blurry"],
                    "status": "REJECTED",
                    "score": 0.0,
                    "missing_items": [],
                    "inconsistencies": [],
                    "scan_time": 0.0,
                    "scan_id": None,
                    "mandatory_present": 0,
                    "mandatory_total": 0,
                },
            ],
        }

    try:
        resp = client.get(f"/batch/{job_id}/export.csv")
        assert resp.status_code == 200
        assert resp.headers["Content-Disposition"] == f'attachment; filename="labelguard_batch_{job_id}.csv"'
        assert resp.data.startswith(b"\xef\xbb\xbf")

        rows = _parse_csv(resp.data.decode("utf-8"))
        assert len(rows) == 3
        # Rejected row comes first in risk order
        assert rows[1][1] == "blurry.jpg"
        assert rows[1][2] == "REJECTED"
        assert rows[1][4] == ""
        assert rows[1][6] == "Image too blurry"
        assert rows[2][1] == "ok.jpg"
        assert rows[2][2] == "COMPLIANT"
        assert rows[2][4] == "8 of 8"
    finally:
        with web_app._batch_lock:
            web_app.BATCH_JOBS.pop(job_id, None)


def test_batch_job_fills_scanned_at():
    client = web_app.app.test_client()
    job_id = "testjob_ts"
    with web_app._batch_lock:
        web_app.BATCH_JOBS[job_id] = {
            "total": 1,
            "done": 0,
            "category": "Food",
            "results": [],
        }

    fake_result = {
        "filename": "ok.jpg",
        "rejected": False,
        "reasons": [],
        "status": "COMPLIANT",
        "score": 100.0,
        "missing_items": [],
        "inconsistencies": [],
        "scan_time": 0.42,
        "scan_id": 11,
        "mandatory_present": 3,
        "mandatory_total": 6,
    }
    try:
        with patch.object(web_app, "process_image", return_value=fake_result):
            web_app._run_batch_job(job_id, [(Path("ok.jpg"), "ok.jpg")], "Food")

        resp = client.get(f"/batch/{job_id}/export.csv")
        assert resp.status_code == 200
        rows = _parse_csv(resp.data.decode("utf-8"))
        assert len(rows) == 2
        assert rows[1][4] == "3 of 6"
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", rows[1][9])
    finally:
        with web_app._batch_lock:
            web_app.BATCH_JOBS.pop(job_id, None)


def test_history_export_route():
    client = web_app.app.test_client()
    sample_scans = [
        {
            "id": 2,
            "filename": "newer.jpg",
            "status": "NON_COMPLIANT",
            "compliance_score": 50.0,
            "missing_mandatory": ["MRP_BLOCK"],
            "category": "Food",
            "inconsistencies": [],
            "created_at": "2026-11-30 12:05:00",
        },
        {
            "id": 1,
            "filename": "older.jpg",
            "status": "COMPLIANT",
            "compliance_score": 100.0,
            "missing_mandatory": [],
            "category": "Food",
            "inconsistencies": [],
            "created_at": "2026-11-30 12:00:00",
        },
    ]
    with patch.object(web_app, "get_all_scans", return_value=sample_scans) as mock_get:
        resp = client.get("/history/export.csv")
        mock_get.assert_called_once_with(limit=None)

    assert resp.status_code == 200
    assert resp.headers["Content-Disposition"] == 'attachment; filename="labelguard_history.csv"'
    rows = _parse_csv(resp.data.decode("utf-8"))
    assert len(rows) == 3
    assert rows[1][0] == "2"
    assert rows[1][1] == "newer.jpg"
    assert rows[1][5] == "MRP_BLOCK"
    assert rows[2][0] == "1"


if __name__ == "__main__":
    test_bom_and_header_row()
    test_row_with_missing_item_and_warnings()
    test_csv_injection_prefix()
    test_batch_export_route_risk_order_rejected_and_404()
    test_batch_job_fills_scanned_at()
    test_history_export_route()
    print("Passed 6/6 export tests.")
