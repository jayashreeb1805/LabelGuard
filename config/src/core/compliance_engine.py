"""
Compliance Engine for LabelGuard AI.

Uses YOLO detections and OCR text as evidence.
If YOLO misses a declaration, the engine also searches the full-label
OCR text (keywords + patterns) before calling it missing.
"""

from datetime import date
from typing import Any, Dict, List, Optional, Tuple
import re

import config.config as _app_config
from config.config import (
    CATEGORY_RULES,
    FUZZY_ENABLED,
    LEGAL_QUANTITY_UNITS,
    MANDATORY_DECLARATIONS,
    PRICE_TOLERANCE,
)


MONTHS = r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*"

DATE_PATTERN = (
    r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{0,2}\s*" + MONTHS + r"[\s,.-]*\d{2,4}"
)

PHONE_PATTERN = r"(?:\+?\d[\d\s-]{7,}\d)"
EMAIL_PATTERN = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"


def _levenshtein(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


def _find_fuzzy_keyword_spans(text_upper: str, keyword: str) -> List[Tuple[int, int]]:
    """Return (start, end) spans where token(s) match keyword within edit distance."""
    if not text_upper or not keyword:
        return []

    kw = " ".join(keyword.upper().split())
    if not kw:
        return []

    max_dist = 1 if len(kw) <= 5 else 2
    token_matches = list(re.finditer(r"[A-Z0-9]+", text_upper.upper()))
    kw_words = kw.split()
    spans: List[Tuple[int, int]] = []

    if len(kw_words) == 1:
        for m in token_matches:
            tok = m.group(0)
            if len(tok) < 3 or abs(len(tok) - len(kw)) > max_dist:
                continue
            if _levenshtein(tok, kw) <= max_dist:
                spans.append((m.start(), m.end()))
        return spans

    n = len(kw_words)
    for i in range(len(token_matches) - n + 1):
        group = token_matches[i : i + n]
        candidate = " ".join(m.group(0) for m in group)
        if len(candidate) < 3 or abs(len(candidate) - len(kw)) > max_dist:
            continue
        if _levenshtein(candidate, kw) <= max_dist:
            spans.append((group[0].start(), group[-1].end()))
    return spans


def fuzzy_contains(text_upper: str, keyword: str) -> bool:
    """Check if any token or consecutive token group matches keyword within edit distance."""
    return bool(_find_fuzzy_keyword_spans(text_upper, keyword))


def _is_fuzzy_enabled() -> bool:
    return bool(FUZZY_ENABLED and _app_config.FUZZY_ENABLED)


class ComplianceEngine:

    def __init__(self):
        self.rules = MANDATORY_DECLARATIONS
        self.category_rules = CATEGORY_RULES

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

        required_set = (
            set(self.category_rules[category])
            if category and category in self.category_rules
            else None
        )

        details = []
        verified = 0
        required_total = 0
        unresolved = []   # detected, but text unreadable
        missing = []      # not found anywhere, or found but invalid

        for class_name, rule in self.rules.items():

            if required_set is not None:
                is_required = class_name in required_set
            else:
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
            matched_text = ""

            # Step 1: use the YOLO region + its OCR text
            if is_detected and text and not text.startswith("[OCR Error:"):
                validity, remarks = self._validate_text(class_name, text)

            # Step 2: if not confirmed, search the full-label OCR text
            if validity is not True:
                ok, fb_remarks, fb_match = self._search_full_text(class_name, full_upper)
                if ok:
                    validity = True
                    remarks = fb_remarks
                    matched_text = fb_match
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
                "matched_text": matched_text,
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

        report = {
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

        inconsistencies = self._check_consistency(declarations_text)
        report["inconsistencies"] = inconsistencies
        if inconsistencies and not missing:
            report["status"] = "UNSURE"

        return report

    # ------------------------------------------------------------------
    @staticmethod
    def _clip_snippet(text: str, max_len: int = 60) -> str:
        cleaned = " ".join(text.split()).strip()
        return cleaned[:max_len].strip()

    def _search_full_text(self, class_name: str, upper: str):
        """Keyword/pattern search on the whole label text."""

        if not upper:
            return False, "", ""

        if class_name == "MRP_BLOCK":
            m = (
                re.search(
                    r"(M\.?R\.?P\.?|MAXIMUM RETAIL PRICE)[^0-9]{0,20}\d+(?:\.\d{1,2})?",
                    upper,
                )
                or re.search(r"INCL\w*\.?\s*OF\s*ALL\s*TAXES", upper)
            )
            if m:
                return True, "MRP found in the label text.", self._clip_snippet(m.group(0))

            m_price = re.search(r"\b(RS\.?|INR|₹)\s*\d{1,5}(\.\d{1,2})?\s*/?-?", upper)
            m_kw = re.search(r"\b(MRP|PRICE|TAXES)\b", upper)
            if m_price and m_kw:
                start = min(m_price.start(), m_kw.start())
                end = max(m_price.end(), m_kw.end())
                snippet = upper[start:end] if end - start <= 60 else f"{m_kw.group(0)} {m_price.group(0)}"
                return True, "MRP found in the label text.", self._clip_snippet(snippet)

            if _is_fuzzy_enabled() and re.search(r"\d", upper):
                for kw in ("MRP", "MAX RETAIL PRICE"):
                    spans = _find_fuzzy_keyword_spans(upper, kw)
                    if spans:
                        start, end = spans[0]
                        m_num = re.search(r"\d+(?:\.\d{1,2})?", upper[end : end + 30])
                        span_end = end + m_num.end() if m_num else end + 20
                        return True, "MRP found in the label text.", self._clip_snippet(upper[start:span_end])

        elif class_name == "NET_QUANTITY":
            m = (
                re.search(
                    r"(NET\s*(QUANTITY|QTY|WT|WEIGHT|CONTENTS?)|NET)[^0-9]{0,15}"
                    r"\d+(?:\.\d+)?\s*(KG|G|GM|MG|ML|L|LTR|LITRE|LITER|PCS|PIECES|N)\b",
                    upper,
                )
                or re.search(
                    r"NET\s*(WT|WEIGHT|QTY|QUANTITY|CONTENTS?)\.?\s*[:\-]?\s*\d+(\.\d+)?\s*(KG|G|GM|GMS|ML|L|LTR)\b",
                    upper,
                )
            )
            if m:
                return True, "Net quantity found in the label text.", self._clip_snippet(m.group(0))

            m_qty = re.search(r"\b\d+(\.\d+)?\s*(G|GM|GMS|KG|ML|L)\b", upper)
            m_net = re.search(r"\bNET\b", upper)
            if m_qty and m_net:
                if 0 <= m_qty.start() - m_net.start() <= 60:
                    snippet = upper[m_net.start() : m_qty.end()]
                else:
                    snippet = f"NET {m_qty.group(0)}"
                return True, "Net quantity found in the label text.", self._clip_snippet(snippet)

        elif class_name == "MANUFACTURING_DATE":
            m = (
                re.search(
                    r"(MFG|MFD|MANUFACTUR\w*|PACKED\s*ON|PKD|PACKING|PACKAGING)"
                    r".{0,30}?(" + DATE_PATTERN + r")",
                    upper,
                )
                or re.search(
                    r"(MFG|MFD|MANUFACTUR\w*|PACKED|PKD)\.?\s*(DATE|ON)?\s*[:\-]?\s*\d{1,2}\s*[A-Z]{3,9}\s*\d{2,4}",
                    upper,
                )
                or re.search(
                    r"\b(M[FTEP][GQ6]|MFG|MFD|MTG|PKD|PACKED|PACKING)\b\.?\s*(DATE|DT|ON)?\s*[:.\-]?.{0,30}?("
                    + DATE_PATTERN
                    + r")",
                    upper,
                )
            )
            if m:
                return True, "Manufacturing/packing date found in the label text.", self._clip_snippet(m.group(0))

            for m in re.finditer(r"\bDATE\b.{0,15}?(" + DATE_PATTERN + r")", upper):
                date_start = m.start(1)
                preceding = upper[max(0, date_start - 12):date_start]
                if not re.search(r"\b(EXP|EXPIRY|USE|BEST)\b", preceding):
                    return True, "Manufacturing/packing date found in the label text.", self._clip_snippet(m.group(0))

            date_matches = list(re.finditer(DATE_PATTERN, upper))
            dates = [dm.group(0) for dm in date_matches]
            if len(set(dates)) >= 2 and re.search(
                r"\b(USE\s*BY|BEST\s*BEFORE|EXPIRY|EXP)\b", upper
            ):
                return True, "Manufacturing/packing date found in the label text.", self._clip_snippet(date_matches[0].group(0))

            if _is_fuzzy_enabled() and re.search(DATE_PATTERN, upper):
                for kw in ("MFG", "MFD", "MANUFACTURED", "PACKED ON"):
                    spans = _find_fuzzy_keyword_spans(upper, kw)
                    if spans:
                        start, end = spans[0]
                        m_date = re.search(DATE_PATTERN, upper[end:])
                        snippet = (
                            upper[start : end + m_date.end()]
                            if m_date and (end + m_date.end() - start) <= 60
                            else f"{upper[start:end]} {m_date.group(0) if m_date else ''}"
                        )
                        return True, "Manufacturing/packing date found in the label text.", self._clip_snippet(snippet)

        elif class_name == "EXPIRY_DATE":
            m = (
                re.search(
                    r"(USE\s*BY|BEST\s*BEFORE|EXPIRY|EXP\b|EXPIRES?)"
                    r".{0,30}?(" + DATE_PATTERN + r")",
                    upper,
                )
                or re.search(
                    r"(BEST\s*BEFORE|USE\s*BEFORE|EXPIRY).{0,25}?\d+\s*MONTHS?\s*(FROM|OF)\s*(THE\s*)?(DATE\s*OF\s*)?(MFG|MANUFACTUR\w*|PACKAGING|PACKING)",
                    upper,
                )
            )
            if m:
                return True, "Expiry / use-by date found in the label text.", self._clip_snippet(m.group(0))

            if _is_fuzzy_enabled():
                m_date = re.search(DATE_PATTERN, upper) or re.search(r"\d+\s*MONTHS?", upper)
                if m_date:
                    for kw in ("BEST BEFORE", "USE BY", "EXPIRY"):
                        spans = _find_fuzzy_keyword_spans(upper, kw)
                        if spans:
                            start, end = spans[0]
                            snippet = (
                                upper[start : m_date.end()]
                                if 0 <= m_date.start() - start and m_date.end() - start <= 60
                                else f"{upper[start:end]} {m_date.group(0)}"
                            )
                            return True, "Expiry / use-by date found in the label text.", self._clip_snippet(snippet)

        elif class_name == "CONSUMER_CARE":
            m_kw = re.search(
                r"(CONSUMER|CUSTOMER)\s*(CARE|SERVICES?|SUPPORT|HELP)"
                r"|TOLL\s*FREE|FEEDBACK|QUERIES",
                upper,
            )
            m_contact = re.search(EMAIL_PATTERN, upper) or re.search(PHONE_PATTERN, upper)
            if m_kw and m_contact:
                if 0 <= m_contact.start() - m_kw.start() <= 60:
                    snippet = upper[m_kw.start() : m_contact.end()]
                else:
                    snippet = f"{m_kw.group(0)}: {m_contact.group(0)}"
                return True, "Consumer care details found in the label text.", self._clip_snippet(snippet)

            if _is_fuzzy_enabled() and m_contact:
                for kw in ("CUSTOMER CARE", "TOLL FREE"):
                    spans = _find_fuzzy_keyword_spans(upper, kw)
                    if spans:
                        start, end = spans[0]
                        if 0 <= m_contact.start() - start <= 60:
                            snippet = upper[start : m_contact.end()]
                        else:
                            snippet = f"{upper[start:end]}: {m_contact.group(0)}"
                        return True, "Consumer care details found in the label text.", self._clip_snippet(snippet)

        elif class_name == "MANUFACTURER_DETAILS":
            m_kw = re.search(
                r"(MANUFACTURED|MARKETED|PACKED|PACKED\s*BY|IMPORTED)"
                r"\s*(&|AND|BY|AT)?",
                upper,
            )
            m_det = re.search(
                r"\b(PVT|LTD|LIMITED|INDUSTRIES|FOODS|HOLDINGS|PLOT|ROAD|INDIA)\b"
                r"|\b\d{6}\b",
                upper,
            )
            if m_kw and m_det:
                if m_det.end() > m_kw.start() and m_det.end() - m_kw.start() <= 60:
                    snippet = upper[m_kw.start() : m_det.end()]
                else:
                    snippet = upper[m_kw.start() : m_kw.start() + 60]
                return True, "Manufacturer / marketer details found in the label text.", self._clip_snippet(snippet)

            if _is_fuzzy_enabled() and m_det:
                spans = _find_fuzzy_keyword_spans(upper, "MANUFACTURED")
                if spans:
                    start, _ = spans[0]
                    snippet = upper[start : start + 60]
                    return True, "Manufacturer / marketer details found in the label text.", self._clip_snippet(snippet)

        elif class_name == "COUNTRY_OF_ORIGIN":
            m = re.search(
                r"\b(MADE IN|COUNTRY OF ORIGIN|PRODUCT OF)\b(?:\s*[:\-]?\s*[A-Z]+(?:\s+[A-Z]+){0,2})?",
                upper,
            )
            if m:
                return True, "Country-of-origin wording found in the label text.", self._clip_snippet(m.group(0))

        elif class_name == "UNIT_SALE_PRICE":
            m = re.search(
                r"(UNIT\s*SALE\s*PRICE|PER\s*(KG|G|100\s*G|100\s*ML|L|UNIT))"
                r"[^0-9]{0,15}\d+(?:\.\d+)?(?:\s*/\s*[A-Z0-9]+)?",
                upper,
            )
            if m:
                return True, "Unit sale price found in the label text.", self._clip_snippet(m.group(0))

        elif class_name == "GENERIC_NAME":
            m = re.search(
                r"\b(CHIPS|WAFERS|SNACK|SNACKS|BISCUIT|BISCUITS|COOKIES|NAMKEEN|"
                r"NOODLES|BREAD|CAKE|RUSK|PASTA|MASALA|SPICE|SPICES|FLOUR|ATTA|"
                r"RICE|OIL|SALT|SUGAR|TEA|COFFEE|JUICE|DRINK|SOAP|SHAMPOO|"
                r"DETERGENT|BUTTER|CHEESE|MILK|JAM|SAUCE|KETCHUP|PICKLE|"
                r"CHOCOLATE|CANDY|FLAVOURED|FLAVORED|POTATO)\b",
                upper,
            )
            if m:
                return True, "Product name found in the label text.", self._clip_snippet(m.group(0))

        return False, "", ""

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

    # ------------------------------------------------------------------
    _UNIT_TO_BASE: Dict[str, Tuple[str, float]] = {
        "mg": ("g", 0.001),
        "g": ("g", 1.0),
        "gm": ("g", 1.0),
        "gms": ("g", 1.0),
        "gram": ("g", 1.0),
        "grams": ("g", 1.0),
        "kg": ("g", 1000.0),
        "kgs": ("g", 1000.0),
        "kilogram": ("g", 1000.0),
        "kilograms": ("g", 1000.0),
        "ml": ("ml", 1.0),
        "l": ("ml", 1000.0),
        "ltr": ("ml", 1000.0),
        "ltrs": ("ml", 1000.0),
        "litre": ("ml", 1000.0),
        "litres": ("ml", 1000.0),
        "liter": ("ml", 1000.0),
        "liters": ("ml", 1000.0),
        "cm": ("m", 0.01),
        "m": ("m", 1.0),
        "n": ("count", 1.0),
        "nos": ("count", 1.0),
        "no": ("count", 1.0),
        "pc": ("count", 1.0),
        "pcs": ("count", 1.0),
        "piece": ("count", 1.0),
        "pieces": ("count", 1.0),
        "unit": ("count", 1.0),
        "units": ("count", 1.0),
    }

    _MONTH_MAP: Dict[str, int] = {
        "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4,
        "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8,
        "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
    }

    _EXTRACT_DATE_RE = (
        r"(?:"
        + r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
        + r"|\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
        + r"|\d{1,2}(?:ST|ND|RD|TH)?[\s,.\-]*" + MONTHS + r"[\s,.\-]*\d{2,4}"
        + r"|" + MONTHS + r"[\s,.\-]+\d{1,2}(?:ST|ND|RD|TH)?[\s,.\-]+\d{2,4}"
        + r"|" + MONTHS + r"[\s,.\-]*\d{2,4}"
        + r"|\d{1,2}[-/.]\d{2,4}"
        + r")"
    )

    def _build_full_text(self, declarations_text: Dict[str, str]) -> str:
        """Combine FULL_IMAGE and all other readable OCR entries into normalized text."""
        parts: List[str] = []
        full_img = declarations_text.get("FULL_IMAGE", "")
        if full_img and not str(full_img).startswith("[OCR Error:"):
            parts.append(str(full_img))
        for key, val in declarations_text.items():
            if key != "FULL_IMAGE" and val and not str(val).startswith("[OCR Error:"):
                parts.append(str(val))
        cleaned = self._clean_ocr_text(" ".join(parts))
        return re.sub(r"\s+", " ", cleaned)

    @staticmethod
    def _truncate_at(window: str, stop_pattern: str) -> str:
        stop = re.search(stop_pattern, window, re.IGNORECASE)
        return window[: stop.start()] if stop else window

    def _extract_date_near_keywords(
        self,
        full_norm: str,
        full_upper: str,
        exact_patterns: Tuple[str, ...],
        fuzzy_keywords: Tuple[str, ...],
        stop_pattern: str,
        allow_plain_date_keyword: bool = False,
    ) -> Optional[date]:
        """Extract a date following exact or fuzzy keywords within a short window."""
        for pattern in exact_patterns:
            for m in re.finditer(pattern, full_norm, re.IGNORECASE):
                window = self._truncate_at(
                    full_norm[m.end() : m.end() + 30], stop_pattern
                )
                dm = re.search(self._EXTRACT_DATE_RE, window, re.IGNORECASE)
                if dm:
                    parsed = self._parse_date(dm.group(0))
                    if parsed is not None:
                        return parsed

        if allow_plain_date_keyword:
            for m in re.finditer(
                r"\bDATE\b.{0,15}?(" + self._EXTRACT_DATE_RE + r")",
                full_norm,
                re.IGNORECASE,
            ):
                preceding = full_upper[max(0, m.start(1) - 15) : m.start(1)]
                if re.search(r"\b(EXP|EXPIRY|USE|BEST)\b", preceding):
                    continue
                if _is_fuzzy_enabled() and any(
                    fuzzy_contains(preceding, kw)
                    for kw in ("EXPIRY", "USE BY", "BEST BEFORE")
                ):
                    continue
                parsed = self._parse_date(m.group(1))
                if parsed is not None:
                    return parsed

        if _is_fuzzy_enabled():
            for kw in fuzzy_keywords:
                for _, end in _find_fuzzy_keyword_spans(full_upper, kw):
                    window = self._truncate_at(
                        full_norm[end : end + 30], stop_pattern
                    )
                    dm = re.search(self._EXTRACT_DATE_RE, window, re.IGNORECASE)
                    if dm:
                        parsed = self._parse_date(dm.group(0))
                        if parsed is not None:
                            return parsed

        return None

    def _extract_mfg_date_from_full_text(
        self, full_norm: str, full_upper: str
    ) -> Optional[date]:
        return self._extract_date_near_keywords(
            full_norm,
            full_upper,
            exact_patterns=(
                r"\b(?:MFG|MFD|MTG|PKD|PACKED\s*ON|PACKED|PACKING|PACKAGING|M[FTEP][GQ6]|MANUFACTUR\w*)\b\.?\s*(?:DATE|DT|ON)?\s*[:.\-]?",
            ),
            fuzzy_keywords=("MFG", "MFD", "MANUFACTURED", "PACKED ON"),
            stop_pattern=r"\b(?:USE\s*BY|USE\s*BEFORE|BEST\s*BEFORE|EXPIRY|EXPIRES?|EXP)\b",
            allow_plain_date_keyword=True,
        )

    def _extract_exp_date_from_full_text(
        self, full_norm: str, full_upper: str
    ) -> Optional[date]:
        return self._extract_date_near_keywords(
            full_norm,
            full_upper,
            exact_patterns=(
                r"\b(?:USE\s*BY|USE\s*BEFORE|BEST\s*BEFORE|EXPIRY|EXPIRES?|EXP)\b\.?\s*(?:DATE|DT|ON)?\s*[:.\-]?",
            ),
            fuzzy_keywords=("BEST BEFORE", "USE BY", "EXPIRY"),
            stop_pattern=r"\b(?:MFG|MFD|MTG|PKD|PACKED\s*ON|MANUFACTUR\w*)\b",
            allow_plain_date_keyword=False,
        )

    def _extract_mrp_from_full_text(
        self, full_norm: str, full_upper: str
    ) -> Optional[float]:
        def _price_in_window(window: str) -> Optional[float]:
            w = self._truncate_at(window, r"\bUNIT\s*SALE\s*PRICE\b")
            for pm in re.finditer(
                r"(?:₹|RS\.?|INR)?\s*[:.\-]?\s*(\d+(?:\.\d+)?)", w, re.IGNORECASE
            ):
                tail = w[pm.end() :]
                if re.match(
                    r"\s*(?:/-\s*)?(?:/|\bPER\b)\s*(?:\d+(?:\.\d+)?\s*)?[A-Za-z]+",
                    tail,
                    re.IGNORECASE,
                ):
                    continue
                val = float(pm.group(1))
                if val > 0:
                    return val
            return None

        for m in re.finditer(
            r"\b(?:M\.?R\.?P\.?|MAXIMUM\s+RETAIL\s+PRICE)\b(?:\s*\([^)]*\))?",
            full_norm,
            re.IGNORECASE,
        ):
            val = _price_in_window(full_norm[m.end() : m.end() + 35])
            if val is not None:
                return val

        if _is_fuzzy_enabled():
            for kw in ("MRP", "MAX RETAIL PRICE"):
                for _, end in _find_fuzzy_keyword_spans(full_upper, kw):
                    val = _price_in_window(full_norm[end : end + 35])
                    if val is not None:
                        return val

        if re.search(
            r"INCL\w*\.?\s*OF\s*ALL\s*TAXES|\b(?:MRP|PRICE|TAXES)\b", full_upper
        ):
            for pm in re.finditer(
                r"(?:₹|RS\.?|INR)\s*[:.\-]?\s*(\d+(?:\.\d+)?)",
                full_norm,
                re.IGNORECASE,
            ):
                tail = full_norm[pm.end() :]
                if re.match(
                    r"\s*(?:/-\s*)?(?:/|\bPER\b)\s*(?:\d+(?:\.\d+)?\s*)?[A-Za-z]+",
                    tail,
                    re.IGNORECASE,
                ):
                    continue
                val = float(pm.group(1))
                if val > 0:
                    return val

        return None

    def _extract_quantity_from_full_text(
        self, full_norm: str, full_upper: str
    ) -> Optional[Tuple[float, str]]:
        stop_words = {
            "rs", "inr", "of", "all", "taxes", "tax",
            "month", "months", "day", "days", "year", "years", "per",
        }

        def _qty_in_window(window: str) -> Optional[Tuple[float, str]]:
            w = self._truncate_at(
                window, r"\b(?:UNIT\s*SALE\s*PRICE|M\.?R\.?P\.?|PER)\b"
            )
            for qm in re.finditer(
                r"(?:(\d+(?:\.\d+)?)\s*[xX×]\s*)?(\d+(?:\.\d+)?)\s*([A-Za-z]+)\.?\b",
                w,
            ):
                unit = qm.group(3)
                if unit.lower() in stop_words:
                    continue
                mult = float(qm.group(1)) if qm.group(1) else 1.0
                qty = float(qm.group(2)) * mult
                if qty > 0:
                    return qty, unit
            return None

        for m in re.finditer(
            r"\bNET\s*(?:QUANTITY|QTY|WT|WEIGHT|CONTENTS?)?\b\.?",
            full_norm,
            re.IGNORECASE,
        ):
            parsed = _qty_in_window(full_norm[m.end() : m.end() + 30])
            if parsed is not None:
                return parsed

        if _is_fuzzy_enabled():
            for kw in ("NET QTY", "NET WT", "NET WEIGHT", "NET QUANTITY"):
                for _, end in _find_fuzzy_keyword_spans(full_upper, kw):
                    parsed = _qty_in_window(full_norm[end : end + 30])
                    if parsed is not None:
                        return parsed

        if re.search(r"\bNET\b", full_upper):
            for qm in re.finditer(
                r"\b(\d+(?:\.\d+)?)\s*(KG|G|GM|GMS|MG|ML|L|LTR)\b",
                full_norm,
                re.IGNORECASE,
            ):
                preceding = full_upper[max(0, qm.start() - 10) : qm.start()]
                if re.search(r"(?:/|\bPER)\s*$", preceding):
                    continue
                qty = float(qm.group(1))
                if qty > 0:
                    return qty, qm.group(2)

        return None

    def _extract_unit_price_from_full_text(
        self, full_norm: str, full_upper: str
    ) -> Optional[Tuple[float, float, str]]:
        def _usp_in_window(window: str) -> Optional[Tuple[float, float, str]]:
            for m in re.finditer(
                r"(?:(?:₹|RS\.?|INR)\s*[:.\-]?\s*)?(\d+(?:\.\d+)?)\s*"
                r"(?:/-\s*)?(?:/|\bPER\b)\s*(?:(\d+(?:\.\d+)?)\s*)?([A-Za-z]+)\.?\b",
                window,
                re.IGNORECASE,
            ):
                if re.match(r"\s*/\s*\d{2,4}\b", window[m.end() :]):
                    continue
                price = float(m.group(1))
                ref_qty = float(m.group(2)) if m.group(2) else 1.0
                unit = m.group(3)
                if unit.lower() not in self._UNIT_TO_BASE:
                    continue
                if price > 0 and ref_qty > 0:
                    return price, ref_qty, unit

            for m in re.finditer(
                r"\bPER\b\s*(?:(\d+(?:\.\d+)?)\s*)?([A-Za-z]+)\.?\s*[:.\-]?\s*"
                r"(?:₹|RS\.?|INR)\s*[:.\-]?\s*(\d+(?:\.\d+)?)",
                window,
                re.IGNORECASE,
            ):
                ref_qty = float(m.group(1)) if m.group(1) else 1.0
                unit = m.group(2)
                price = float(m.group(3))
                if unit.lower() not in self._UNIT_TO_BASE:
                    continue
                if price > 0 and ref_qty > 0:
                    return price, ref_qty, unit

            return None

        for m in re.finditer(r"\bUNIT\s*SALE\s*PRICE\b", full_norm, re.IGNORECASE):
            parsed = _usp_in_window(full_norm[m.end() : m.end() + 45])
            if parsed is not None:
                return parsed

        if _is_fuzzy_enabled():
            for _, end in _find_fuzzy_keyword_spans(full_upper, "UNIT SALE PRICE"):
                parsed = _usp_in_window(full_norm[end : end + 45])
                if parsed is not None:
                    return parsed

        return _usp_in_window(full_norm)

    def _check_consistency(
        self, declarations_text: Dict[str, str]
    ) -> List[Dict[str, str]]:
        """Run cross-field consistency checks on parsed declaration values."""
        inconsistencies: List[Dict[str, str]] = []

        mrp_text = declarations_text.get("MRP_BLOCK", "") or ""
        qty_text = declarations_text.get("NET_QUANTITY", "") or ""
        usp_text = declarations_text.get("UNIT_SALE_PRICE", "") or ""
        mfg_text = declarations_text.get("MANUFACTURING_DATE", "") or ""
        exp_text = declarations_text.get("EXPIRY_DATE", "") or ""

        full_norm = self._build_full_text(declarations_text)
        full_upper = full_norm.upper()

        mrp = self._parse_mrp(mrp_text)
        if mrp is None and full_norm:
            mrp = self._extract_mrp_from_full_text(full_norm, full_upper)

        qty_parsed = self._parse_quantity(qty_text)
        if qty_parsed is None and full_norm:
            qty_parsed = self._extract_quantity_from_full_text(full_norm, full_upper)

        usp_parsed = self._parse_unit_price(usp_text)
        if usp_parsed is None and full_norm:
            usp_parsed = self._extract_unit_price_from_full_text(full_norm, full_upper)

        # 1. Unit sale price vs MRP / net quantity
        if mrp is not None and qty_parsed is not None and usp_parsed is not None:
            qty_val, qty_unit = qty_parsed
            usp_price, usp_ref_qty, usp_unit = usp_parsed
            qty_base = self._UNIT_TO_BASE.get(qty_unit.lower())
            usp_base = self._UNIT_TO_BASE.get(usp_unit.lower())
            if (
                qty_base is not None
                and usp_base is not None
                and qty_base[0] == usp_base[0]
            ):
                base_qty = qty_val * qty_base[1]
                base_usp_qty = usp_ref_qty * usp_base[1]
                if base_qty > 0 and base_usp_qty > 0:
                    expected_per_base = mrp / base_qty
                    actual_per_base = usp_price / base_usp_qty
                    if expected_per_base > 0:
                        rel_diff = (
                            abs(actual_per_base - expected_per_base)
                            / expected_per_base
                        )
                        if rel_diff > PRICE_TOLERANCE:
                            base_unit = qty_base[0]
                            inconsistencies.append({
                                "rule": "UNIT_SALE_PRICE_MISMATCH",
                                "message": (
                                    f"Unit sale price Rs. {actual_per_base:.2f} per {base_unit}, "
                                    f"but MRP / net quantity gives about Rs. {expected_per_base:.2f} per {base_unit}."
                                ),
                            })

        mfg_date = self._parse_date(mfg_text)
        if mfg_date is None and full_norm:
            mfg_date = self._extract_mfg_date_from_full_text(full_norm, full_upper)

        exp_date = self._parse_date(exp_text)
        if exp_date is None and full_norm:
            exp_date = self._extract_exp_date_from_full_text(full_norm, full_upper)

        # 2. Manufacturing date must be before expiry date
        if mfg_date is not None and exp_date is not None:
            if mfg_date >= exp_date:
                inconsistencies.append({
                    "rule": "DATE_ORDER",
                    "message": (
                        f"Manufacturing date ({mfg_date.isoformat()}) is not "
                        f"before expiry date ({exp_date.isoformat()})."
                    ),
                })

        # 3. Manufacturing date must not be in the future
        if mfg_date is not None and mfg_date > date.today():
            inconsistencies.append({
                "rule": "FUTURE_MANUFACTURING_DATE",
                "message": (
                    f"Manufacturing date ({mfg_date.isoformat()}) is in the future."
                ),
            })

        # 4. Net quantity unit must be in LEGAL_QUANTITY_UNITS
        if qty_parsed is not None:
            _, qty_unit = qty_parsed
            legal_lower = {u.lower() for u in LEGAL_QUANTITY_UNITS}
            if qty_unit not in LEGAL_QUANTITY_UNITS and qty_unit.lower() not in legal_lower:
                inconsistencies.append({
                    "rule": "LEGAL_QUANTITY_UNIT",
                    "message": (
                        f"Net quantity unit '{qty_unit}' is not in legal units "
                        f"({', '.join(LEGAL_QUANTITY_UNITS)})."
                    ),
                })

        return inconsistencies

    # ------------------------------------------------------------------
    @staticmethod
    def _clean_ocr_text(text: str) -> str:
        text = (text or "").strip()
        if not text or text.startswith("[OCR Error:"):
            return ""
        return re.sub(r"(?<=\d),(?=\d)", "", text)

    def _parse_mrp(self, text: str) -> Optional[float]:
        cleaned = self._clean_ocr_text(text)
        if not cleaned:
            return None
        match = re.search(
            r"(?:₹|RS\.?|INR)\s*[:.\-]?\s*(\d+(?:\.\d+)?)",
            cleaned,
            re.IGNORECASE,
        )
        if not match:
            match = re.search(
                r"(?:M\.?R\.?P\.?|MAXIMUM\s+RETAIL\s+PRICE)[^0-9]{0,30}?(\d+(?:\.\d+)?)",
                cleaned,
                re.IGNORECASE,
            )
        if not match:
            match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(?:/-)?\s*$", cleaned)
        if not match:
            return None
        value = float(match.group(1))
        return value if value > 0 else None

    def _parse_quantity(self, text: str) -> Optional[Tuple[float, str]]:
        cleaned = self._clean_ocr_text(text)
        if not cleaned:
            return None
        match = re.search(
            r"(?:(\d+(?:\.\d+)?)\s*[xX×]\s*)?(\d+(?:\.\d+)?)\s*([A-Za-z]+)\.?\b",
            cleaned,
        )
        if not match:
            return None
        mult = float(match.group(1)) if match.group(1) else 1.0
        qty = float(match.group(2)) * mult
        unit = match.group(3)
        if qty <= 0:
            return None
        return qty, unit

    def _parse_unit_price(self, text: str) -> Optional[Tuple[float, float, str]]:
        cleaned = self._clean_ocr_text(text)
        if not cleaned:
            return None
        match = re.search(
            r"(?:(?:₹|RS\.?|INR)\s*[:.\-]?\s*)?(\d+(?:\.\d+)?)\s*"
            r"(?:/-\s*)?(?:/|\bPER\b)\s*(?:(\d+(?:\.\d+)?)\s*)?([A-Za-z]+)\.?\b",
            cleaned,
            re.IGNORECASE,
        )
        if not match:
            return None
        price = float(match.group(1))
        ref_qty = float(match.group(2)) if match.group(2) else 1.0
        unit = match.group(3)
        if price <= 0 or ref_qty <= 0:
            return None
        return price, ref_qty, unit

    def _parse_date(self, text: str) -> Optional[date]:
        cleaned = self._clean_ocr_text(text).upper()
        if not cleaned:
            return None

        def _norm_year(y_str: str) -> int:
            y = int(y_str)
            if len(y_str) <= 2:
                return 2000 + y if y < 80 else 1900 + y
            return y

        def _make_date(y: int, m: int, d: int) -> Optional[date]:
            try:
                return date(y, m, d)
            except ValueError:
                return None

        # 1. YYYY-MM-DD / YYYY/MM/DD
        m = re.search(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", cleaned)
        if m:
            return _make_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))

        # 2. DD/MM/YYYY or DD-MM-YY
        m = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b", cleaned)
        if m:
            a, b, y = int(m.group(1)), int(m.group(2)), _norm_year(m.group(3))
            day, month = (b, a) if (b > 12 and a <= 12) else (a, b)
            return _make_date(y, month, day)

        # 3. DD MON YYYY
        m = re.search(
            r"\b(\d{1,2})(?:ST|ND|RD|TH)?[\s,.\-]*(" + MONTHS + r")[\s,.\-]*(\d{2,4})\b",
            cleaned,
        )
        if m:
            month = self._MONTH_MAP.get(m.group(2)[:3])
            if month:
                return _make_date(_norm_year(m.group(3)), month, int(m.group(1)))

        # 4. MON DD, YYYY
        m = re.search(
            r"\b(" + MONTHS + r")[\s,.\-]+(\d{1,2})(?:ST|ND|RD|TH)?[\s,.\-]+(\d{2,4})\b",
            cleaned,
        )
        if m:
            month = self._MONTH_MAP.get(m.group(1)[:3])
            if month:
                return _make_date(_norm_year(m.group(3)), month, int(m.group(2)))

        # 5. MM/YYYY or MM/YY
        m = re.search(r"\b(\d{1,2})[-/.](\d{2,4})\b", cleaned)
        if m:
            month, year = int(m.group(1)), _norm_year(m.group(2))
            if 1 <= month <= 12:
                return _make_date(year, month, 1)

        # 6. MON YYYY or MON YY
        m = re.search(r"\b(" + MONTHS + r")[\s,.\-]*(\d{2,4})\b", cleaned)
        if m:
            month = self._MONTH_MAP.get(m.group(1)[:3])
            if month:
                return _make_date(_norm_year(m.group(2)), month, 1)

        return None