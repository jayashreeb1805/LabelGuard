"""
Compliance Engine for LabelGuard AI.

Uses YOLO detections and OCR text as evidence.
If YOLO misses a declaration, the engine also searches the full-label
OCR text (keywords + patterns) before calling it missing.
"""

from typing import Any, Dict, List, Optional
import re

from config.config import MANDATORY_DECLARATIONS


MONTHS = r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*"

DATE_PATTERN = (
    r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{0,2}\s*" + MONTHS + r"[\s,.-]*\d{2,4}"
)

PHONE_PATTERN = r"(?:\+?\d[\d\s-]{7,}\d)"
EMAIL_PATTERN = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"


class ComplianceEngine:

    def __init__(self):
        self.rules = MANDATORY_DECLARATIONS

    # ------------------------------------------------------------------
    def evaluate(
        self,
        detections: List[Dict[str, Any]],
        declarations_text: Dict[str, str],
        category: Optional[str] = None,
        country_of_origin_applicable: Optional[bool] = None,
    ) -> Dict[str, Any]:

        detected_classes = {
            d.get("class_name")
            for d in (detections or [])
            if d.get("class_name")
        }

        declarations_text = declarations_text or {}

        # All text read from the label, used for the keyword fallback
        full_text = " ".join(
            t for t in declarations_text.values() if t
        )
        full_upper = re.sub(r"\s+", " ", full_text.upper())

        details = []
        verified = 0
        required_total = 0
        unresolved = []   # detected, but text unreadable
        missing = []      # not found anywhere, or found but invalid

        for class_name, rule in self.rules.items():

            is_required = rule.get("mandatory", False)

            if class_name == "COUNTRY_OF_ORIGIN":
                is_required = country_of_origin_applicable is True

            if is_required:
                required_total += 1

            is_detected = class_name in detected_classes
            text = (declarations_text.get(class_name, "") or "").strip()

            validity = None
            remarks = ""
            found_in_text = False

            # Step 1: use the YOLO region + its OCR text
            if is_detected and text and not text.startswith("[OCR Error:"):
                validity, remarks = self._validate_text(class_name, text)

            # Step 2: if not confirmed, search the full-label OCR text
            if validity is not True:
                ok, fb_remarks = self._search_full_text(class_name, full_upper)
                if ok:
                    validity = True
                    remarks = fb_remarks
                    found_in_text = True

            # Step 3: still not confirmed, work out the reason
            if validity is not True:
                if not is_detected:
                    validity = False
                    remarks = (
                        "Not detected by the model and not found in the "
                        "label text. Please verify manually."
                    )
                elif not text or text.startswith("[OCR Error:"):
                    validity = None
                    remarks = (
                        "Region detected, but readable text is unavailable. "
                        "Manual verification is needed."
                    )
                # else: validity is False with the remark from _validate_text

            if is_required:
                if validity is True:
                    verified += 1
                elif validity is False:
                    missing.append(class_name)
                else:
                    unresolved.append(class_name)

            details.append({
                "class_name": class_name,
                "description": rule.get("description", class_name),
                "rule_ref": rule.get("rule_ref", ""),
                "severity": rule.get("severity", "INFO"),
                "mandatory": is_required,
                "is_detected": is_detected or found_in_text,
                "found_in_text": found_in_text,
                "extracted_text": text,
                "is_valid": validity,
                "remarks": remarks,
            })

        if missing:
            status = "NON_COMPLIANT"
        elif unresolved:
            status = "UNSURE"
        elif required_total > 0 and verified == required_total:
            status = "COMPLIANT"
        else:
            status = "UNSURE"

        score = round(
            (verified / required_total) * 100, 1
        ) if required_total else 0.0

        return {
            "status": status,
            "compliance_score": score,
            "mandatory_present": verified,
            "mandatory_total": required_total,
            "missing_mandatory": missing,
            "unverified_mandatory": unresolved,
            "category": category,
            "declarations": details,
            "disclaimer": (
                "This is an AI-assisted preliminary label inspection, "
                "not official legal certification."
            ),
        }

    # ------------------------------------------------------------------
    def _search_full_text(self, class_name: str, upper: str):
        """Keyword/pattern search on the whole label text."""

        if not upper:
            return False, ""

        if class_name == "MRP_BLOCK":
            if (
                re.search(
                    r"(M\.?R\.?P\.?|MAXIMUM RETAIL PRICE)[^0-9]{0,20}\d", upper
                )
                or re.search(r"INCL\w*\.?\s*OF\s*ALL\s*TAXES", upper)
                or (
                    re.search(r"\b(RS\.?|INR|₹)\s*\d{1,5}(\.\d{1,2})?\s*/?-?", upper)
                    and re.search(r"\b(MRP|PRICE|TAXES)\b", upper)
                )
            ):
                return True, "MRP found in the label text."

        elif class_name == "NET_QUANTITY":
            if (
                re.search(
                    r"(NET\s*(QUANTITY|QTY|WT|WEIGHT|CONTENTS?)|NET)[^0-9]{0,15}"
                    r"\d+(?:\.\d+)?\s*(KG|G|GM|MG|ML|L|LTR|LITRE|LITER|PCS|PIECES|N)\b",
                    upper,
                )
                or re.search(
                    r"NET\s*(WT|WEIGHT|QTY|QUANTITY|CONTENTS?)\.?\s*[:\-]?\s*\d+(\.\d+)?\s*(KG|G|GM|GMS|ML|L|LTR)\b",
                    upper,
                )
                or (
                    re.search(r"\b\d+(\.\d+)?\s*(G|GM|GMS|KG|ML|L)\b", upper)
                    and re.search(r"\bNET\b", upper)
                )
            ):
                return True, "Net quantity found in the label text."

        elif class_name == "MANUFACTURING_DATE":
            if (
                re.search(
                    r"(MFG|MFD|MANUFACTUR\w*|PACKED\s*ON|PKD|PACKING|PACKAGING)"
                    r".{0,30}?(" + DATE_PATTERN + r")",
                    upper,
                )
                or re.search(
                    r"(MFG|MFD|MANUFACTUR\w*|PACKED|PKD)\.?\s*(DATE|ON)?\s*[:\-]?\s*\d{1,2}\s*[A-Z]{3,9}\s*\d{2,4}",
                    upper,
                )
            ):
                return True, "Manufacturing/packing date found in the label text."

            if re.search(
                r"\b(M[FTEP][GQ6]|MFG|MFD|MTG|PKD|PACKED|PACKING)\b\.?\s*(DATE|DT|ON)?\s*[:.\-]?.{0,30}?("
                + DATE_PATTERN
                + r")",
                upper,
            ):
                return True, "Manufacturing/packing date found in the label text."

            for m in re.finditer(r"\bDATE\b.{0,15}?(" + DATE_PATTERN + r")", upper):
                date_start = m.start(1)
                preceding = upper[max(0, date_start - 12):date_start]
                if not re.search(r"\b(EXP|EXPIRY|USE|BEST)\b", preceding):
                    return True, "Manufacturing/packing date found in the label text."

            dates = [m.group(0) for m in re.finditer(DATE_PATTERN, upper)]
            if len(set(dates)) >= 2 and re.search(
                r"\b(USE\s*BY|BEST\s*BEFORE|EXPIRY|EXP)\b", upper
            ):
                return True, "Manufacturing/packing date found in the label text."

        elif class_name == "EXPIRY_DATE":
            if (
                re.search(
                    r"(USE\s*BY|BEST\s*BEFORE|EXPIRY|EXP\b|EXPIRES?)"
                    r".{0,30}?(" + DATE_PATTERN + r")",
                    upper,
                )
                or re.search(
                    r"(BEST\s*BEFORE|USE\s*BEFORE|EXPIRY).{0,25}?\d+\s*MONTHS?\s*(FROM|OF)\s*(THE\s*)?(DATE\s*OF\s*)?(MFG|MANUFACTUR\w*|PACKAGING|PACKING)",
                    upper,
                )
            ):
                return True, "Expiry / use-by date found in the label text."

        elif class_name == "CONSUMER_CARE":
            if re.search(
                r"(CONSUMER|CUSTOMER)\s*(CARE|SERVICES?|SUPPORT|HELP)"
                r"|TOLL\s*FREE|FEEDBACK|QUERIES",
                upper,
            ) and (re.search(EMAIL_PATTERN, upper) or re.search(PHONE_PATTERN, upper)):
                return True, "Consumer care details found in the label text."

        elif class_name == "MANUFACTURER_DETAILS":
            if re.search(
                r"(MANUFACTURED|MARKETED|PACKED|PACKED\s*BY|IMPORTED)"
                r"\s*(&|AND|BY|AT)?",
                upper,
            ) and re.search(
                r"\b(PVT|LTD|LIMITED|INDUSTRIES|FOODS|HOLDINGS|PLOT|ROAD|INDIA)\b"
                r"|\b\d{6}\b",
                upper,
            ):
                return True, "Manufacturer / marketer details found in the label text."

        elif class_name == "COUNTRY_OF_ORIGIN":
            if re.search(r"\b(MADE IN|COUNTRY OF ORIGIN|PRODUCT OF)\b", upper):
                return True, "Country-of-origin wording found in the label text."

        elif class_name == "UNIT_SALE_PRICE":
            if re.search(
                r"(UNIT\s*SALE\s*PRICE|PER\s*(KG|G|100\s*G|100\s*ML|L|UNIT))"
                r"[^0-9]{0,15}\d",
                upper,
            ):
                return True, "Unit sale price found in the label text."

        elif class_name == "GENERIC_NAME":
            if re.search(
                r"\b(CHIPS|WAFERS|SNACK|SNACKS|BISCUIT|BISCUITS|COOKIES|NAMKEEN|"
                r"NOODLES|BREAD|CAKE|RUSK|PASTA|MASALA|SPICE|SPICES|FLOUR|ATTA|"
                r"RICE|OIL|SALT|SUGAR|TEA|COFFEE|JUICE|DRINK|SOAP|SHAMPOO|"
                r"DETERGENT|BUTTER|CHEESE|MILK|JAM|SAUCE|KETCHUP|PICKLE|"
                r"CHOCOLATE|CANDY|FLAVOURED|FLAVORED|POTATO)\b",
                upper,
            ):
                return True, "Product name found in the label text."

        return False, ""

    # ------------------------------------------------------------------
    def _validate_text(self, class_name: str, text: str):

        value = text.strip()
        upper = value.upper()

        if class_name == "MRP_BLOCK":
            pattern = r"(MRP|MAXIMUM RETAIL PRICE|₹|RS\.?|INR)\s*[:.]?\s*\d"
            if re.search(pattern, upper):
                return True, "Price-related text was detected."
            return False, "MRP-related text was detected but its format could not be verified."

        if class_name == "NET_QUANTITY":
            pattern = r"\d+(?:\.\d+)?\s*(KG|G|MG|ML|L|LTR|LITRE|LITER|PCS|PIECES)"
            if re.search(pattern, upper):
                return True, "Quantity and unit were detected."
            return False, "A clear quantity and measurement unit were not identified."

        if class_name in ("MANUFACTURING_DATE", "EXPIRY_DATE"):
            if re.search(DATE_PATTERN, upper):
                return True, "Date-like text was detected."
            return False, "A recognizable date format was not identified."

        if class_name == "CONSUMER_CARE":
            has_contact = bool(
                re.search(EMAIL_PATTERN, upper)
                or re.search(PHONE_PATTERN, value)
            )
            if has_contact:
                return True, "A phone number or email address was detected."
            return False, "A recognizable phone number or email was not identified."

        if class_name == "COUNTRY_OF_ORIGIN":
            if re.search(r"\b(MADE IN|COUNTRY OF ORIGIN|PRODUCT OF)\b", upper):
                return True, "Country-of-origin wording was detected."
            return False, "Country-of-origin wording was not identified."

        if class_name == "GENERIC_NAME":
            if len(value.split()) >= 1:
                return True, "Product-name text was extracted."
            return False, "Product name could not be identified."

        if class_name == "MANUFACTURER_DETAILS":
            has_address_or_contact = bool(
                re.search(r"\b(PIN|PINCODE|ADDRESS|MANUFACTURED BY|MARKETED BY)\b", upper)
                or re.search(r"\b\d{6}\b", value)
            )
            if has_address_or_contact:
                return True, "Manufacturer-related details were detected."
            return False, "Manufacturer address or related details need verification."

        if class_name == "UNIT_SALE_PRICE":
            if re.search(r"(₹|RS\.?|INR)\s*\d", upper):
                return True, "Price-related text was detected."
            return False, "A recognizable unit sale price was not identified."

        if value:
            return True, "Text was extracted; manual verification is recommended."

        return False, "No readable text was extracted."