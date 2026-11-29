from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config.config as app_config
from src.core import compliance_engine
from src.core.compliance_engine import ComplianceEngine, fuzzy_contains


def test_mtg_accepted_for_mfg():
    assert fuzzy_contains("MTG", "MFG") is True


def test_mig_accepted_for_mfg():
    assert fuzzy_contains("MIG", "MFG") is True


def test_manufacturd_accepted():
    assert fuzzy_contains("MANUFACTURD", "MANUFACTURED") is True


def test_milk_rejected_for_mfg():
    assert fuzzy_contains("MILK", "MFG") is False


def test_short_token_ignored():
    assert fuzzy_contains("MG 500", "MFG") is False


def test_toll_fre_accepted():
    assert fuzzy_contains("TOLL FRE", "TOLL FREE") is True
    engine = ComplianceEngine()
    ok, *_ = engine._search_full_text("CONSUMER_CARE", "TOLL FRE 1800-123-4567")
    assert ok is True


def test_flag_off_old_behaviour():
    engine = ComplianceEngine()
    prev_cfg = app_config.FUZZY_ENABLED
    prev_mod = compliance_engine.FUZZY_ENABLED
    try:
        app_config.FUZZY_ENABLED = False
        compliance_engine.FUZZY_ENABLED = False
        ok_mfg, *_ = engine._search_full_text("MANUFACTURING_DATE", "MIG 12 AUG 2024")
        ok_care, *_ = engine._search_full_text("CONSUMER_CARE", "TOLL FRE 1800-123-4567")
        ok_mrp, *_ = engine._search_full_text("MRP_BLOCK", "MAX RETAL PRCE 50")
        assert ok_mfg is False
        assert ok_care is False
        assert ok_mrp is False
    finally:
        app_config.FUZZY_ENABLED = prev_cfg
        compliance_engine.FUZZY_ENABLED = prev_mod


def test_full_sentence_verifies_manufacturing_date():
    engine = ComplianceEngine()
    for sentence in ("Mig: Date: 12 AUG 2024", "Mig: 12 AUG 2024"):
        report = engine.evaluate([], {"GENERIC_NAME": sentence})
        mfg_entry = next(
            d for d in report["declarations"] if d["class_name"] == "MANUFACTURING_DATE"
        )
        assert mfg_entry["is_valid"] is True, mfg_entry
        assert mfg_entry["found_in_text"] is True, mfg_entry
        assert "MANUFACTURING_DATE" not in report["missing_mandatory"]


if __name__ == "__main__":
    tests = [
        test_mtg_accepted_for_mfg,
        test_mig_accepted_for_mfg,
        test_manufacturd_accepted,
        test_milk_rejected_for_mfg,
        test_short_token_ignored,
        test_toll_fre_accepted,
        test_flag_off_old_behaviour,
        test_full_sentence_verifies_manufacturing_date,
    ]
    for fn in tests:
        fn()
    print(f"Passed {len(tests)}/{len(tests)} fuzzy matching tests.")
