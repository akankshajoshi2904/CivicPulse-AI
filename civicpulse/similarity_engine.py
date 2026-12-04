"""Semantic/lexical similarity detection, duplicate guard, and hotspot identification."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from civicpulse.preprocessing import basic_clean, format_location_display, normalize_location
from civicpulse.taxonomy import FALLBACK_CATEGORY


@dataclass
class DuplicateCheckResult:
    is_duplicate: bool
    similarity: float
    existing_id: Optional[int]
    existing_problem: str
    existing_created_at: str


def _build_similarity_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    lowercase=True,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                ),
            ),
        ],
        transformer_weights={"word": 1.2, "char": 0.6},
    )


def find_similar_reports(
    problem: str,
    reports_df: pd.DataFrame,
    location: str = "",
    category: Optional[str] = None,
    min_similarity: float = 0.24,
    top_k: int = 5,
) -> pd.DataFrame:
    """Find textually related prior reports while filtering out unrelated ones."""
    if reports_df is None or reports_df.empty:
        return pd.DataFrame()

    query_clean = basic_clean(problem)
    if not query_clean:
        return pd.DataFrame()

    df = reports_df.copy().reset_index(drop=True)
    corpus = [basic_clean(t) for t in df["problem"].fillna("").astype(str).tolist()]
    valid_mask = [bool(c) for c in corpus]
    if not any(valid_mask):
        return pd.DataFrame()

    vectorizer = _build_similarity_vectorizer()
    matrix = vectorizer.fit_transform(corpus + [query_clean])
    sims = cosine_similarity(matrix[-1], matrix[:-1])[0]

    df["similarity"] = sims
    loc_key = normalize_location(location)
    df["same_area"] = (
        df["location"].fillna("").astype(str).map(normalize_location) == loc_key
        if loc_key
        else False
    )

    if category and category != FALLBACK_CATEGORY and "category" in df.columns:
        df["same_category"] = df["category"].astype(str) == category
    else:
        df["same_category"] = False

    # Require meaningful similarity; raise bar slightly if category disagrees
    effective_min = np.where(
        (df["same_category"]) | (category in (None, FALLBACK_CATEGORY)),
        min_similarity,
        max(min_similarity + 0.14, 0.38),
    )
    filtered = df[df["similarity"] >= effective_min].copy()
    if filtered.empty:
        return filtered

    # Rank primarily by text similarity with modest relevance boost for same area/category
    filtered["relevance_score"] = (
        filtered["similarity"]
        + filtered["same_area"].astype(float) * 0.08
        + filtered["same_category"].astype(float) * 0.05
    )
    filtered = filtered.sort_values(
        ["relevance_score", "similarity"], ascending=[False, False]
    )
    return filtered.head(top_k).reset_index(drop=True)


def detect_duplicate_submission(
    problem: str,
    location: str,
    reports_df: pd.DataFrame,
    similarity_threshold: float = 0.88,
) -> DuplicateCheckResult:
    """Detect near-identical reports in the same normalized location."""
    if reports_df is None or reports_df.empty:
        return DuplicateCheckResult(False, 0.0, None, "", "")

    loc_key = normalize_location(location)
    query_clean = basic_clean(problem)
    if not query_clean or not loc_key:
        return DuplicateCheckResult(False, 0.0, None, "", "")

    same_area = reports_df[
        reports_df["location"].fillna("").astype(str).map(normalize_location) == loc_key
    ].copy()
    if same_area.empty:
        return DuplicateCheckResult(False, 0.0, None, "", "")

    # Exact normalized text match
    same_area["_clean"] = same_area["problem"].fillna("").astype(str).map(basic_clean)
    exact = same_area[same_area["_clean"] == query_clean]
    if not exact.empty:
        row = exact.iloc[0]
        return DuplicateCheckResult(
            is_duplicate=True,
            similarity=1.0,
            existing_id=int(row["id"]) if "id" in row and pd.notna(row["id"]) else None,
            existing_problem=str(row["problem"]),
            existing_created_at=str(row.get("created_at", "")),
        )

    corpus = same_area["_clean"].tolist()
    vectorizer = _build_similarity_vectorizer()
    matrix = vectorizer.fit_transform(corpus + [query_clean])
    sims = cosine_similarity(matrix[-1], matrix[:-1])[0]
    best_idx = int(np.argmax(sims))
    best_sim = float(sims[best_idx])

    if best_sim >= similarity_threshold:
        row = same_area.iloc[best_idx]
        return DuplicateCheckResult(
            is_duplicate=True,
            similarity=round(best_sim, 3),
            existing_id=int(row["id"]) if "id" in row and pd.notna(row["id"]) else None,
            existing_problem=str(row["problem"]),
            existing_created_at=str(row.get("created_at", "")),
        )

    return DuplicateCheckResult(False, round(best_sim, 3), None, "", "")


def identify_hotspots(
    reports_df: pd.DataFrame,
    min_reports: int = 2,
    reference_time: Optional[datetime] = None,
) -> pd.DataFrame:
    """Identify recurring issues and emerging hotspots across areas & categories.

    Distinguishes early recurring signals from active hotspot candidates and
    explicitly flags them as citizen-report indicators rather than confirmed
    real-world emergencies.
    """
    columns = [
        "location",
        "category",
        "reports",
        "unique_descriptions",
        "avg_risk",
        "max_risk",
        "high_critical_count",
        "recent_7d_reports",
        "latest_reported_at",
        "hotspot_stage",
        "advisory_note",
    ]
    if reports_df is None or reports_df.empty:
        return pd.DataFrame(columns=columns)

    df = reports_df.copy()
    df["location_key"] = df["location"].fillna("").astype(str).map(normalize_location)
    df = df[df["location_key"] != ""].copy()
    if df.empty:
        return pd.DataFrame(columns=columns)

    df["clean_problem"] = df["problem"].fillna("").astype(str).map(basic_clean)
    df["display_location"] = df["location"].fillna("").astype(str).map(format_location_display)
    df["risk_num"] = pd.to_numeric(df["risk_score"], errors="coerce").fillna(0.0)
    df["is_high_crit"] = df["severity"].isin(["High", "Critical"]).astype(int)
    df["parsed_ts"] = pd.to_datetime(df.get("created_at"), errors="coerce")

    now = reference_time or datetime.now()
    cutoff_7d = now - timedelta(days=7)
    df["is_recent_7d"] = (df["parsed_ts"] >= cutoff_7d).fillna(False).astype(int)

    grouped = (
        df.groupby(["location_key", "category"], as_index=False)
        .agg(
            location=("display_location", "first"),
            reports=("id", "count"),
            unique_descriptions=("clean_problem", "nunique"),
            avg_risk=("risk_num", "mean"),
            max_risk=("risk_num", "max"),
            high_critical_count=("is_high_crit", "sum"),
            recent_7d_reports=("is_recent_7d", "sum"),
            latest_reported_at=("created_at", "max"),
        )
    )

    recurring = grouped[grouped["reports"] >= min_reports].copy()
    if recurring.empty:
        return pd.DataFrame(columns=columns)

    stages: List[str] = []
    notes: List[str] = []
    for _, row in recurring.iterrows():
        cnt = int(row["reports"])
        uniq = int(row["unique_descriptions"])
        max_r = float(row["max_risk"])
        if (cnt >= 4 and uniq >= 2) or cnt >= 5:
            stages.append("Confirmed High-Frequency Cluster")
            notes.append(
                f"{cnt} community reports ({uniq} distinct descriptions) — strong recurring indicator; verify locally before treating as an emergency."
            )
        elif cnt >= 3 or (cnt >= 2 and max_r >= 60):
            stages.append("Active Hotspot Candidate")
            notes.append(
                "Elevated repeat frequency or severity score — emerging local hotspot candidate requiring field verification."
            )
        else:
            stages.append("Emerging Signal")
            notes.append(
                "Early repeat indicator (2 reports) — monitor for additional independent complaints."
            )

    recurring["avg_risk"] = recurring["avg_risk"].round(1)
    recurring["max_risk"] = recurring["max_risk"].round(0).astype(int)
    recurring["hotspot_stage"] = stages
    recurring["advisory_note"] = notes

    return (
        recurring[columns]
        .sort_values(["reports", "max_risk", "location"], ascending=[False, False, True])
        .reset_index(drop=True)
    )


def summarize_area_risk(reports_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate area-level complaint counts and average risk for exploration."""
    if reports_df is None or reports_df.empty:
        return pd.DataFrame()
    df = reports_df.copy()
    df["location_key"] = df["location"].fillna("").astype(str).map(normalize_location)
    df = df[df["location_key"] != ""].copy()
    if df.empty:
        return pd.DataFrame()
    df["display_location"] = df["location"].fillna("").astype(str).map(format_location_display)
    df["risk_num"] = pd.to_numeric(df["risk_score"], errors="coerce").fillna(0.0)
    df["is_high_crit"] = df["severity"].isin(["High", "Critical"]).astype(int)

    summary = (
        df.groupby("location_key", as_index=False)
        .agg(
            area=("display_location", "first"),
            total_reports=("id", "count"),
            categories_affected=("category", "nunique"),
            avg_risk=("risk_num", "mean"),
            high_critical_reports=("is_high_crit", "sum"),
        )
        .sort_values(["total_reports", "avg_risk"], ascending=[False, False])
        .reset_index(drop=True)
    )
    summary["avg_risk"] = summary["avg_risk"].round(1)
    return summary
