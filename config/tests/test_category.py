from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.compliance_engine import ComplianceEngine


BASE_SIX = {
    "GENERIC_NAME",
    "NET_QUANTITY",
    "MANUFACTURING_DATE",
    "MRP_BLOCK",
    "MANUFACTURER_DETAILS",
    "CONSUMER_CARE",
}


def _required_set(report):
    return {
        d["class_name"]
        for d in report["declarations"]
        if d.get("mandatory")
    }


def test_food_category_required_set():
    engine = ComplianceEngine()
    report = engine.evaluate([], {}, category="Food")
    expected = BASE_SIX | {"EXPIRY_DATE"}
    assert _required_set(report) == expected
    assert report["mandatory_total"] == 7
    assert report["category"] == "Food"


def test_cosmetics_drugs_category_required_set():
    engine = ComplianceEngine()
    report = engine.evaluate([], {}, category="Cosmetics/Drugs")
    expected = BASE_SIX | {"EXPIRY_DATE"}
    assert _required_set(report) == expected
    assert report["mandatory_total"] == 7
    assert report["category"] == "Cosmetics/Drugs"


def test_electronics_other_category_required_set():
    engine = ComplianceEngine()
    report = engine.evaluate([], {}, category="Electronics/Other")
    assert _required_set(report) == BASE_SIX
    assert report["mandatory_total"] == 6
    assert report["category"] == "Electronics/Other"


def test_imported_goods_category_required_set():
    engine = ComplianceEngine()
    report = engine.evaluate([], {}, category="Imported goods")
    expected = BASE_SIX | {"COUNTRY_OF_ORIGIN"}
    assert _required_set(report) == expected
    assert report["mandatory_total"] == 7
    assert report["category"] == "Imported goods"


def test_no_category_old_behaviour():
    engine = ComplianceEngine()
    report_none = engine.evaluate([], {})
    assert _required_set(report_none) == BASE_SIX
    assert report_none["mandatory_total"] == 6
    assert report_none["category"] is None

    report_coo = engine.evaluate([], {}, country_of_origin_applicable=True)
    assert _required_set(report_coo) == BASE_SIX | {"COUNTRY_OF_ORIGIN"}
    assert report_coo["mandatory_total"] == 7


if __name__ == "__main__":
    tests = [
        test_food_category_required_set,
        test_cosmetics_drugs_category_required_set,
        test_electronics_other_category_required_set,
        test_imported_goods_category_required_set,
        test_no_category_old_behaviour,
    ]
    for fn in tests:
        fn()
    print(f"Passed {len(tests)}/{len(tests)} category tests.")
