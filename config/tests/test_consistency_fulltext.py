from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.compliance_engine import ComplianceEngine


def test_fulltext_mfg_after_expiry():
    engine = ComplianceEngine()
    full_text = (
        "Potato Chips Net Wt: 500 g "
        "Mfg Date: 12 AUG 2025 Use By: 11 FEB 2025 "
        "MRP Rs. 100 (Incl. of all taxes) "
        "Manufactured by ABC Foods Pvt Ltd, Plot 1, Delhi 110001 "
        "Consumer Care: care@abcfoods.in"
    )
    report = engine.evaluate([], {"FULL_IMAGE": full_text})
    rules = [item["rule"] for item in report["inconsistencies"]]
    assert "DATE_ORDER" in rules, report["inconsistencies"]
    assert report["missing_mandatory"] == [], report["missing_mandatory"]
    assert report["status"] == "UNSURE", report


def test_fulltext_mfg_in_future():
    engine = ComplianceEngine()
    full_text = (
        "Potato Chips Net Wt: 500 g "
        "Mfg Date: 01 JAN 2099 "
        "MRP Rs. 100 (Incl. of all taxes) "
        "Manufactured by ABC Foods Pvt Ltd, Plot 1, Delhi 110001 "
        "Consumer Care: care@abcfoods.in"
    )
    report = engine.evaluate([], {"FULL_IMAGE": full_text})
    rules = [item["rule"] for item in report["inconsistencies"]]
    assert "FUTURE_MANUFACTURING_DATE" in rules, report["inconsistencies"]
    assert report["missing_mandatory"] == [], report["missing_mandatory"]
    assert report["status"] == "UNSURE", report


def test_fulltext_unit_price_wrong():
    engine = ComplianceEngine()
    full_text = (
        "Potato Chips Net Wt: 500 g "
        "Mfg Date: 12 AUG 2025 Use By: 12 AUG 2026 "
        "MRP Rs. 100 Unit Sale Price: Rs. 0.50 per g "
        "Manufactured by ABC Foods Pvt Ltd, Plot 1, Delhi 110001 "
        "Consumer Care: care@abcfoods.in"
    )
    report = engine.evaluate([], {"FULL_IMAGE": full_text})
    rules = [item["rule"] for item in report["inconsistencies"]]
    assert "UNIT_SALE_PRICE_MISMATCH" in rules, report["inconsistencies"]
    assert report["missing_mandatory"] == [], report["missing_mandatory"]
    assert report["status"] == "UNSURE", report


def test_fulltext_correct_label_stays_compliant():
    engine = ComplianceEngine()
    full_text = (
        "Potato Chips Net Wt: 500 g "
        "Mfg Date: 12 AUG 2025 Use By: 12 AUG 2026 "
        "MRP Rs. 100 Unit Sale Price: Rs. 0.20 per g "
        "Manufactured by ABC Foods Pvt Ltd, Plot 1, Delhi 110001 "
        "Consumer Care: care@abcfoods.in"
    )
    report = engine.evaluate([], {"FULL_IMAGE": full_text})
    assert report["inconsistencies"] == [], report["inconsistencies"]
    assert report["missing_mandatory"] == [], report["missing_mandatory"]
    assert report["status"] == "COMPLIANT", report
    assert report["compliance_score"] == 100.0


if __name__ == "__main__":
    tests = [
        test_fulltext_mfg_after_expiry,
        test_fulltext_mfg_in_future,
        test_fulltext_unit_price_wrong,
        test_fulltext_correct_label_stays_compliant,
    ]
    for fn in tests:
        fn()
    print(f"Passed {len(tests)}/{len(tests)} full-text consistency tests.")
