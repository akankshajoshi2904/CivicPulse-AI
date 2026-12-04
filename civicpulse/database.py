"""Safe SQLite database operations and backward-compatible migrations."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from civicpulse.preprocessing import format_location_display, normalize_location

DEFAULT_DB_PATH = "civicpulse.db"

_REQUIRED_COLUMNS: List[Tuple[str, str]] = [
    ("additional_details", "TEXT DEFAULT ''"),
    ("predicted_category", "TEXT"),
    ("confidence", "REAL"),
    ("needs_review", "INTEGER DEFAULT 0"),
    ("user_corrected", "INTEGER DEFAULT 0"),
    ("risk_breakdown", "TEXT"),
    ("normalized_location", "TEXT"),
    ("latitude", "REAL"),
    ("longitude", "REAL"),
    ("status", "TEXT DEFAULT 'Open'"),
]


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_and_migrate_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Create the reports table if needed and safely migrate existing schemas
    without deleting or altering existing complaint records.
    """
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                problem TEXT,
                location TEXT,
                category TEXT,
                severity TEXT,
                risk_score INTEGER,
                created_at TEXT
            )
            """
        )

        existing_cols = {
            row["name"]
            for row in cursor.execute("PRAGMA table_info(reports)").fetchall()
        }
        for col_name, col_def in _REQUIRED_COLUMNS:
            if col_name not in existing_cols:
                cursor.execute(f"ALTER TABLE reports ADD COLUMN {col_name} {col_def}")

        # Backfill normalized_location, predicted_category, and status safely for legacy rows
        legacy_rows = cursor.execute(
            "SELECT id, location, category, normalized_location, predicted_category, status FROM reports"
        ).fetchall()
        for row in legacy_rows:
            norm_loc = normalize_location(row["location"])
            pred_cat = row["predicted_category"] or row["category"]
            row_status = row["status"] or "Open"
            if (
                row["normalized_location"] is None
                or row["predicted_category"] is None
                or row["status"] is None
            ):
                cursor.execute(
                    """
                    UPDATE reports
                    SET normalized_location = COALESCE(normalized_location, ?),
                        predicted_category = COALESCE(predicted_category, ?),
                        status = COALESCE(status, ?)
                    WHERE id = ?
                    """,
                    (norm_loc, pred_cat, row_status, row["id"]),
                )

        conn.commit()
    finally:
        conn.close()


def save_report(
    problem: str,
    location: str,
    category: str,
    severity: str,
    risk_score: int,
    db_path: str = DEFAULT_DB_PATH,
    additional_details: str = "",
    predicted_category: Optional[str] = None,
    confidence: Optional[float] = None,
    needs_review: bool = False,
    user_corrected: bool = False,
    risk_breakdown: Optional[Dict[str, Any]] = None,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    created_at: Optional[str] = None,
) -> int:
    """Persist a validated complaint record and return the inserted row ID."""
    init_and_migrate_db(db_path)
    clean_problem = str(problem or "").strip()
    clean_location = format_location_display(location)
    norm_loc = normalize_location(clean_location)
    timestamp = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    breakdown_json = json.dumps(risk_breakdown) if risk_breakdown is not None else None

    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO reports (
                problem,
                location,
                category,
                severity,
                risk_score,
                created_at,
                additional_details,
                predicted_category,
                confidence,
                needs_review,
                user_corrected,
                risk_breakdown,
                normalized_location,
                latitude,
                longitude,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_problem,
                clean_location,
                str(category),
                str(severity),
                int(max(0, min(100, risk_score))),
                timestamp,
                str(additional_details or "").strip(),
                str(predicted_category or category),
                float(confidence) if confidence is not None else None,
                1 if needs_review else 0,
                1 if user_corrected else 0,
                breakdown_json,
                norm_loc,
                float(latitude) if latitude is not None else None,
                float(longitude) if longitude is not None else None,
                "Open",
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)
    finally:
        conn.close()


def update_report_category(
    report_id: int,
    new_category: str,
    new_severity: Optional[str] = None,
    new_risk_score: Optional[int] = None,
    new_risk_breakdown: Optional[Dict[str, Any]] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Allow a user/reviewer to confirm or correct an uncertain category."""
    init_and_migrate_db(db_path)
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        if new_severity is not None and new_risk_score is not None:
            cursor.execute(
                """
                UPDATE reports
                SET category = ?,
                    severity = ?,
                    risk_score = ?,
                    risk_breakdown = COALESCE(?, risk_breakdown),
                    user_corrected = 1,
                    needs_review = 0
                WHERE id = ?
                """,
                (
                    str(new_category),
                    str(new_severity),
                    int(max(0, min(100, new_risk_score))),
                    json.dumps(new_risk_breakdown) if new_risk_breakdown else None,
                    int(report_id),
                ),
            )
        else:
            cursor.execute(
                """
                UPDATE reports
                SET category = ?,
                    user_corrected = 1,
                    needs_review = 0
                WHERE id = ?
                """,
                (str(new_category), int(report_id)),
            )
        conn.commit()
    finally:
        conn.close()


def _normalize_reports_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df["problem"] = df["problem"].fillna("").astype(str)
    df["location"] = df["location"].fillna("Unspecified Area").astype(str).map(format_location_display)
    df["normalized_location"] = df["location"].map(normalize_location)
    df["category"] = df["category"].fillna("Other / Unclassified").astype(str)
    df["severity"] = df["severity"].fillna("Low").astype(str)
    df["status"] = df["status"].fillna("Open").astype(str) if "status" in df.columns else "Open"
    df["risk_score"] = pd.to_numeric(df["risk_score"], errors="coerce").fillna(0).astype(int)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["needs_review"] = pd.to_numeric(df["needs_review"], errors="coerce").fillna(0).astype(int)
    df["user_corrected"] = pd.to_numeric(df["user_corrected"], errors="coerce").fillna(0).astype(int)
    df["additional_details"] = df["additional_details"].fillna("").astype(str)
    df["created_at_dt"] = pd.to_datetime(df["created_at"], errors="coerce")
    return df


def load_reports(db_path: str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load all community reports safely, normalizing missing/invalid fields."""
    init_and_migrate_db(db_path)
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query("SELECT * FROM reports ORDER BY id DESC", conn)
    finally:
        conn.close()
    return _normalize_reports_df(df)


def query_reports(
    db_path: str = DEFAULT_DB_PATH,
    category: Optional[str] = None,
    area: Optional[str] = None,
    severities: Optional[List[str]] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    keyword: Optional[str] = None,
) -> pd.DataFrame:
    """Database-driven parameterized filtering for the Community Dashboard."""
    init_and_migrate_db(db_path)
    clauses: List[str] = []
    params: List[Any] = []

    if category and category != "All Categories":
        clauses.append("category = ?")
        params.append(str(category))

    if area and area != "All Areas":
        clauses.append("normalized_location = ?")
        params.append(normalize_location(area))

    if severities is not None:
        if len(severities) == 0:
            # Explicit empty severity selection returns empty result cleanly
            clauses.append("1 = 0")
        else:
            placeholders = ", ".join(["?"] * len(severities))
            clauses.append(f"severity IN ({placeholders})")
            params.extend([str(s) for s in severities])

    if date_from:
        clauses.append("(created_at IS NULL OR substr(created_at, 1, 10) >= ?)")
        params.append(str(date_from)[:10])

    if date_to:
        clauses.append("(created_at IS NULL OR substr(created_at, 1, 10) <= ?)")
        params.append(str(date_to)[:10])

    if keyword and keyword.strip():
        like_term = f"%{keyword.strip().lower()}%"
        clauses.append("(LOWER(COALESCE(problem, '')) LIKE ? OR LOWER(COALESCE(location, '')) LIKE ?)")
        params.extend([like_term, like_term])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM reports {where_sql} ORDER BY id DESC"

    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(sql, conn, params=params)
    finally:
        conn.close()
    return _normalize_reports_df(df)
