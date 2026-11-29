"""
Legal Metrology Compliance Engine for LabelGuard AI
Evaluates packaged product declarations against the Legal Metrology (Packaged Commodities) Rules, 2011 (India).
"""

from typing import Any, Dict, List, Tuple
import re

from config.config import MANDATORY_DECLARATIONS


class ComplianceEngine:
    """Evaluates presence, completeness, and validity of mandatory packaging declarations."""

    def __init__(self):
        self.rules = MANDATORY_DECLARATIONS

    def evaluate(
        self,
        detections: List[Dict[str, Any]],
        declarations_text: Dict[str, str],
    ) -> Dict[str, Any]:
        """
        Runs comprehensive Legal Metrology compliance checks.

        Args:
            detections: List of detection dicts (with 'class_name', 'confidence', 'bbox')
            declarations_text: Mapping from class_name to extracted text from OCR

        Returns:
            Structured compliance report with overall status, score, missing rules, and detailed breakdown.
        """
        detected_classes = {d["class_name"] for d in detections}

        details = []
        mandatory_present = 0
        mandatory_total = sum(1 for r in self.rules.values() if r["mandatory"])
        missing_mandatory = []

        for class_name, rule in self.rules.items():
            is_detected = class_name in detected_classes
            is_mandatory = rule["mandatory"]
            text = declarations_text.get(class_name, "").strip()

            validity_res, remarks = self._validate_declaration_text(class_name, text, is_detected)

            if is_detected and is_mandatory:
                mandatory_present += 1
            elif not is_detected and is_mandatory:
                missing_mandatory.append(class_name)

            details.append(
                {
                    "class_name": class_name,
                    "rule_ref": rule["rule_ref"],
                    "description": rule["description"],
                    "severity": rule["severity"],
                    "is_mandatory": is_mandatory,
                    "is_detected": is_detected,
                    "extracted_text": text,
                    "is_valid": validity_res,
                    "remarks": remarks,
                }
            )

        # Calculate compliance score
        score = round((mandatory_present / max(1, mandatory_total)) * 100, 1)

        if score >= 90.0 and len(missing_mandatory) == 0:
            status = "COMPLIANT"
        elif score >= 50.0:
            status = "PARTIAL"
        else:
            status = "NON_COMPLIANT"

        return {
            "status": status,
            "compliance_score": score,
            "mandatory_present": mandatory_present,
            "mandatory_total": mandatory_total,
            "missing_mandatory": missing_mandatory,
            "declarations": details,
        }

    def _validate_declaration_text(
        self,
        class_name: str,
        text: str,
        is_detected: bool,
    ) -> Tuple[bool, str]:
        """Validates specific declaration textual patterns under Indian packaging norms."""
        if not is_detected:
            return False, "Declaration missing on the package."

        if not text:
            return True, "Bounding box detected. Text awaiting OCR extraction or unreadable."

        upper_text = text.upper()

        if class_name == "MRP_BLOCK":
            has_currency = any(sym in upper_text for sym in ["₹", "RS", "MRP", "INR"])
            has_numbers = bool(re.search(r"\d+", text))
            has_taxes = any(phrase in upper_text for phrase in ["INCL", "TAX", "ALL TAXES"])

            if not has_currency:
                return False, "Violation: Missing 'MRP', '₹', or 'Rs.' prefix under Rule 6(1)(e)."
            if not has_numbers:
                return False, "Violation: No numeric price amount detected in MRP block."
            if not has_taxes:
                return True, "Compliant amount. Note: 'Inclusive of all taxes' phrase is recommended."
            return True, "Fully compliant MRP declaration."

        elif class_name == "UNIT_SALE_PRICE":
            has_unit = bool(re.search(r"(per|\/)\s*(g|gm|kg|ml|l|ltr|piece|n|unit)", text, re.I))
            has_price = bool(re.search(r"\d+", text))
            if not (has_unit and has_price):
                return True, "Unit sale price detected. Verify format: ₹ X.XX per g/ml under Rule 6(11)."
            return True, "Compliant unit sale price format."

        elif class_name == "NET_QUANTITY":
            has_metric = bool(re.search(r"\d+\s*(g|gm|gms|kg|ml|l|ltr|litres?|n|units?|pieces?|count)", text, re.I))
            if not has_metric:
                return True, "Net quantity block detected. Check standard metric unit representation."
            return True, "Compliant net quantity with standard metric units."

        elif class_name in ("MANUFACTURING_DATE", "EXPIRY_DATE"):
            has_date = bool(re.search(r"\d{1,2}[./-]\d{2,4}|\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s*\d{2,4}", text, re.I))
            if not has_date:
                return True, "Date block detected. Check month/year format under Rule 6(1)(d)."
            return True, "Compliant date format."

        elif class_name == "COUNTRY_OF_ORIGIN":
            has_country = any(c in upper_text for c in ["INDIA", "MADE IN", "PRODUCT OF", "ORIGIN", "MFD IN"])
            if not has_country:
                return True, "Country declaration present. Verify clarity under Rule 6(10)."
            return True, "Compliant Country of Origin declaration."

        elif class_name == "CONSUMER_CARE":
            has_contact = any(k in upper_text for k in ["@", "TOLL", "TEL", "PHONE", "EMAIL", "CARE", "HELPLINE", "1800"])
            if not has_contact:
                return True, "Consumer care block present. Ensure phone number or email is clearly legible."
            return True, "Compliant consumer grievance contact details."

        elif class_name == "MANUFACTURER_DETAILS":
            has_mfg = any(k in upper_text for k in ["MFG", "MANUFACTUR", "PACKED BY", "MARKETED BY", "PVT", "LTD", "PLOT", "ROAD"])
            if not has_mfg:
                return True, "Manufacturer details present. Ensure complete postal address is visible."
            return True, "Compliant manufacturer / packer address."

        return True, "Declaration present."

