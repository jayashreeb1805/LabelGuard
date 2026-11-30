"""
CSV Export Utilities for LabelGuard AI
Formats batch and history audit records into Excel-safe CSV text.
"""

import csv
import io
import re
from typing import Any, Iterable, Mapping

CSV_COLUMNS = [
    "scan_id",
    "filename",
    "status",
    "presence_score",
    "declarations_present",
    "missing_items",
    "warnings",
    "scan_time",
    "category",
    "scanned_at",
]

_INJECTION_PREFIXES = ("=", "+", "-", "@")
_SLASH_RATIO_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")


def _format_declarations_present(value: Any) -> str:
    """Format 'X/Y' counts as 'X of Y' so Excel does not parse them as dates."""
    if value is None:
        return ""
    text = str(value)
    match = _SLASH_RATIO_RE.match(text)
    if match:
        return f"{match.group(1)} of {match.group(2)}"
    return text


def _sanitize_cell(value: Any) -> str:
    """Convert cell value to string and guard against CSV formula injection."""
    if value is None:
        return ""
    text = str(value)
    if text and text[0] in _INJECTION_PREFIXES:
        return "'" + text
    return text


def _format_warning(item: Any) -> str:
    """Extract a readable warning message from a string or inconsistency dict."""
    if isinstance(item, Mapping):
        return str(item.get("message") or item.get("rule") or item)
    return str(item)


def _join_list_or_str(value: Any, item_formatter=str) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Iterable):
        return "; ".join(item_formatter(item) for item in value)
    return str(value)


def rows_to_csv(rows: Iterable[Mapping[str, Any]]) -> str:
    """Serialize scan or batch result rows to UTF-8 BOM CSV text."""
    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(CSV_COLUMNS)

    for row in rows:
        scan_id = row.get("scan_id") if "scan_id" in row else row.get("id")
        score = (
            row.get("presence_score")
            if "presence_score" in row
            else (row.get("score") if "score" in row else row.get("compliance_score", ""))
        )
        missing = row.get("missing_items") if "missing_items" in row else row.get("missing_mandatory")
        warnings = row.get("warnings") if "warnings" in row else row.get("inconsistencies")
        scanned_at = row.get("scanned_at") if "scanned_at" in row else row.get("created_at", "")

        cells = [
            "" if scan_id is None else scan_id,
            row.get("filename", ""),
            row.get("status", ""),
            "" if score is None else score,
            _format_declarations_present(row.get("declarations_present", "")),
            _join_list_or_str(missing),
            _join_list_or_str(warnings, _format_warning),
            row.get("scan_time", ""),
            row.get("category") or "",
            "" if scanned_at is None else scanned_at,
        ]
        writer.writerow([_sanitize_cell(c) for c in cells])

    return buf.getvalue()
