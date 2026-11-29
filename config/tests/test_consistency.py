from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.compliance_engine import ComplianceEngine


ALL_DETECTIONS = [
    {"class_name": "GENERIC_NAME"},
    {"class_name": "NET_QUANTITY"},
    {"class_name": "MANUFACTURING_DATE"},
    {"class_name": "EXPIRY_DATE"},
    {"class_name": "MRP_BLOCK"},
    {"class_name": "UNIT_SALE_PRICE"},
    {"class_name": "MANUFACTURER_DETAILS"},
    {"class_name": "CONSUMER_CARE"},
]


def _base_texts(**overrides):
    data = {
        "GENERIC_NAME": "Potato Chips",
        "NET_QUANTITY": "500 g",
        "MANUFACTURING_DATE": "01/05/2025",
        "EXPIRY_DATE": "01/05/2026",
        "MRP_BLOCK": "MRP Rs. 100",
        "UNIT_SALE_PRICE": "Rs. 0.20 per g",
        "MANUFACTURER_DETAILS": "ABC Foods Pvt Ltd, Plot 1, Delhi 110001",
        "CONSUMER_CARE": "Consumer Care: care@abcfoods.in",
    }
    data.update(overrides)
    return data


def test_unit_sale_price_pass():
    engine = ComplianceEngine()
    report = engine.evaluate(
        ALL_DETECTIONS,
        _base_texts(
            MRP_BLOCK="MRP Rs. 100",
            NET_QUANTITY="500 g",
            UNIT_SALE_PRICE="Rs. 200 per kg",
        ),
    )
    assert report["inconsistencies"] == [], report["inconsistencies"]
    assert report["status"] == "COMPLIANT"
    assert report["compliance_score"] == 100.0


def test_unit_sale_price_fail():
    engine = ComplianceEngine()
    report = engine.evaluate(
        ALL_DETECTIONS,
        _base_texts(
            MRP_BLOCK="MRP Rs. 100",
            NET_QUANTITY="500 g",
            UNIT_SALE_PRICE="Rs. 0.50 per g",
        ),
    )
    rules = [item["rule"] for item in report["inconsistencies"]]
    assert "UNIT_SALE_PRICE_MISMATCH" in rules, report["inconsistencies"]
    assert report["status"] == "UNSURE"
    assert report["compliance_score"] == 100.0


def test_mfg_before_exp_pass():
    engine = ComplianceEngine()
    report = engine.evaluate(
        ALL_DETECTIONS,
        _base_texts(
            MANUFACTURING_DATE="01/05/2025",
            EXPIRY_DATE="01/05/2026",
        ),
    )
    assert report["inconsistencies"] == [], report["inconsistencies"]
    assert report["status"] == "COMPLIANT"


def test_mfg_before_exp_fail():
    engine = ComplianceEngine()
    report = engine.evaluate(
        ALL_DETECTIONS,
        _base_texts(
            MANUFACTURING_DATE="01/05/2026",
            EXPIRY_DATE="01/05/2025",
        ),
    )
    rules = [item["rule"] for item in report["inconsistencies"]]
    assert "DATE_ORDER" in rules, report["inconsistencies"]
    assert report["status"] == "UNSURE"


def test_mfg_not_future_pass():
    engine = ComplianceEngine()
    report = engine.evaluate(
        ALL_DETECTIONS,
        _base_texts(
            MANUFACTURING_DATE="15 AUG 2025",
            EXPIRY_DATE="15 AUG 2027",
        ),
    )
    assert report["inconsistencies"] == [], report["inconsistencies"]
    assert report["status"] == "COMPLIANT"


def test_mfg_not_future_fail():
    engine = ComplianceEngine()
    report = engine.evaluate(
        ALL_DETECTIONS,
        _base_texts(
            MANUFACTURING_DATE="01/01/2099",
            EXPIRY_DATE="",
        ),
    )
    rules = [item["rule"] for item in report["inconsistencies"]]
    assert "FUTURE_MANUFACTURING_DATE" in rules, report["inconsistencies"]
    assert report["status"] == "UNSURE"


def test_legal_quantity_unit_pass():
    engine = ComplianceEngine()
    report = engine.evaluate(
        ALL_DETECTIONS,
        _base_texts(
            MRP_BLOCK="MRP Rs. 100",
            NET_QUANTITY="1 L",
            UNIT_SALE_PRICE="Rs. 0.10 per ml",
        ),
    )
    assert report["inconsistencies"] == [], report["inconsistencies"]
    assert report["status"] == "COMPLIANT"


def test_legal_quantity_unit_fail():
    engine = ComplianceEngine()
    report = engine.evaluate(
        ALL_DETECTIONS,
        _base_texts(
            NET_QUANTITY="10 pcs",
            UNIT_SALE_PRICE="",
        ),
    )
    rules = [item["rule"] for item in report["inconsistencies"]]
    assert "LEGAL_QUANTITY_UNIT" in rules, report["inconsistencies"]
    assert report["status"] == "UNSURE"
    assert report["compliance_score"] == 100.0


if __name__ == "__main__":
    tests = [
        test_unit_sale_price_pass,
        test_unit_sale_price_fail,
        test_mfg_before_exp_pass,
        test_mfg_before_exp_fail,
        test_mfg_not_future_pass,
        test_mfg_not_future_fail,
        test_legal_quantity_unit_pass,
        test_legal_quantity_unit_fail,
    ]
    for fn in tests:
        fn()
    print(f"Passed {len(tests)}/{len(tests)} consistency tests.")
