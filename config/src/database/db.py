"""
Database Module for LabelGuard AI
Manages SQLite database initialization, scan records, and compliance audit history.
"""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import json

from config.config import DATABASE_PATH


def get_db_connection() -> sqlite3.Connection:
    """Creates and returns a connection to the SQLite database."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DATABASE_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initializes the database schema if tables do not already exist."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # Table for audit records of each scanned packaging image
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            image_path TEXT NOT NULL,
            annotated_image_path TEXT,
            status TEXT NOT NULL,           -- 'COMPLIANT', 'NON_COMPLIANT', 'PARTIAL'
            compliance_score REAL NOT NULL, -- percentage score (0-100)
            missing_mandatory TEXT,        -- JSON list of missing mandatory declarations
            category TEXT,
            inconsistencies TEXT,          -- JSON list of cross-field consistency warnings
            model_version TEXT DEFAULT 'unknown',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    # Safely migrate existing databases missing nullable columns
    cursor.execute("PRAGMA table_info(scans)")
    existing_columns = {row["name"] for row in cursor.fetchall()}
    if "category" not in existing_columns:
        cursor.execute("ALTER TABLE scans ADD COLUMN category TEXT")
    if "inconsistencies" not in existing_columns:
        cursor.execute("ALTER TABLE scans ADD COLUMN inconsistencies TEXT")
    if "model_version" not in existing_columns:
        cursor.execute("ALTER TABLE scans ADD COLUMN model_version TEXT DEFAULT 'unknown'")

    # Table for individual declaration detections per scan
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS declarations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            bbox_coords TEXT NOT NULL,      -- JSON [x1, y1, x2, y2]
            extracted_text TEXT,
            is_valid INTEGER DEFAULT 1,     -- 1 for valid format, 0 for violation
            notes TEXT,
            FOREIGN KEY (scan_id) REFERENCES scans (id) ON DELETE CASCADE
        )
        """
    )

    conn.commit()
    conn.close()


def save_scan(
    filename: str,
    image_path: str,
    annotated_image_path: Optional[str],
    status: str,
    compliance_score: float,
    missing_mandatory: List[str],
    declarations: List[Dict[str, Any]],
    category: Optional[str] = None,
    inconsistencies: Optional[List[Dict[str, Any]]] = None,
    model_version: str = "unknown",
) -> int:
    """
    Saves a complete scan result and its detected declarations into SQLite.
    Returns the newly created scan_id.
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO scans (filename, image_path, annotated_image_path, status, compliance_score, missing_mandatory, category, inconsistencies, model_version)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            filename,
            image_path,
            annotated_image_path,
            status,
            compliance_score,
            json.dumps(missing_mandatory),
            category,
            json.dumps(inconsistencies) if inconsistencies is not None else None,
            model_version or "unknown",
        ),
    )
    scan_id = cursor.lastrowid

    for dec in declarations:
        cursor.execute(
            """
            INSERT INTO declarations (scan_id, class_name, confidence, bbox_coords, extracted_text, is_valid, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                scan_id,
                dec.get("class_name", ""),
                float(dec.get("confidence", 0.0)),
                json.dumps(dec.get("bbox", [])),
                dec.get("extracted_text", ""),
                1 if dec.get("is_valid", True) else 0,
                dec.get("notes", ""),
            ),
        )

    conn.commit()
    conn.close()
    return scan_id


def get_all_scans(limit: Optional[int] = 50) -> List[Dict[str, Any]]:
    """Retrieves the most recent scans for the history dashboard."""
    conn = get_db_connection()
    cursor = conn.cursor()
    query = """
        SELECT id, filename, image_path, annotated_image_path, status, compliance_score, missing_mandatory, category, inconsistencies, model_version, created_at
        FROM scans
        ORDER BY created_at DESC, id DESC
    """
    if limit is not None:
        cursor.execute(query + " LIMIT ?", (limit,))
    else:
        cursor.execute(query)
    rows = cursor.fetchall()
    conn.close()

    results = []
    for row in rows:
        item = dict(row)
        item["missing_mandatory"] = json.loads(item["missing_mandatory"] or "[]")
        item["inconsistencies"] = json.loads(item.get("inconsistencies") or "[]")
        results.append(item)
    return results


def get_scan_details(scan_id: int) -> Optional[Dict[str, Any]]:
    """Retrieves full details for a given scan, including all detected declarations."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM scans WHERE id = ?", (scan_id,))
    scan_row = cursor.fetchone()
    if not scan_row:
        conn.close()
        return None

    scan_data = dict(scan_row)
    scan_data["missing_mandatory"] = json.loads(scan_data["missing_mandatory"] or "[]")
    scan_data["inconsistencies"] = json.loads(scan_data.get("inconsistencies") or "[]")

    cursor.execute("SELECT * FROM declarations WHERE scan_id = ?", (scan_id,))
    dec_rows = cursor.fetchall()
    conn.close()

    scan_data["declarations"] = []
    for d in dec_rows:
        d_dict = dict(d)
        d_dict["bbox_coords"] = json.loads(d_dict["bbox_coords"] or "[]")
        scan_data["declarations"].append(d_dict)

    return scan_data

