"""Multi-factor civic risk and severity scoring engine.

Risk scores are strictly separate from ML classification confidence and combine
category hazard baseline, textual severity/safety cues, similar-report density,
area recurrence, and recent temporal burst patterns.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd

from civicpulse.preprocessing import basic_clean, normalize_location
from civicpulse.taxonomy import get_category_metadata

_CRITICAL_INDICATORS = (
    "accident",
    "crash",
    "injured",
    "injury",
    "fire",
    "sparking",
    "electrocution",
    "live wire",
    "snapped",
    "collapsed",
    "collapse",
    "gas leak",
    "toxic",
    "bitten",
    "attacked",
    "emergency",
    "ambulance",
    "unsafe",
    "danger",
    "dangerous",
    "falling",
    "flood",
    "flooded",
    "sewage",
    "crime",
    "harassment",
    "snatching",
)

_MODERATE_INDICATORS = (
    "deep",
    "huge",
    "large",
    "severe",
    "heavy",
    "major",
    "blocked",
    "overflowing",
    "broken",
    "stagnant",
    "unbearable",
    "completely",
    "contaminated",
    "muddy",
    "foul",
    "dark",
    "flickering",
    "choked",
    "weeks",
    "days",
)

_VULNERABLE_CONTEXT_TERMS = (
    "school",
    "hospital",
    "clinic",
    "children",
    "kids",
    "elderly",
    "senior",
    "wheelchair",
    "night",
    "dark",
    "pedestrian",
    "two-wheeler",
    "two wheeler",
    "girls",
)


@dataclass
class RiskFactor:
    factor: str
    points: int
    detail: str


@dataclass
class RiskAssessment:
    score: int
    severity: str
    priority_label: str
    factors: List[RiskFactor]
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "severity": self.severity,
            "priority_label": self.priority_label,
            "factors": [asdict(f) for f in self.factors],
            "explanation": self.explanation,
        }


def get_priority_label(severity: str) -> str:
    return {
        "Critical": "Urgent",
        "High": "High",
        "Medium": "Medium",
        "Low": "Normal",
    }.get(severity, severity)


def _count_recent_area_reports(
    existing_reports: Optional[pd.DataFrame],
    location: str,
    category: str,
    reference_time: Optional[datetime] = None,
) -> Dict[str, int]:
    """Count prior reports in same area+category, plus 48h and 7-day bursts."""
    if existing_reports is None or existing_reports.empty:
        return {"same_area_cat": 0, "recent_48h": 0, "recent_7d": 0}

    loc_key = normalize_location(location)
    if not loc_key:
        return {"same_area_cat": 0, "recent_48h": 0, "recent_7d": 0}

    df = existing_reports.copy()
    if "normalized_location" in df.columns and df["normalized_location"].notna().any():
        loc_series = df["normalized_location"].fillna("").astype(str).map(normalize_location)
    else:
        loc_series = df["location"].fillna("").astype(str).map(normalize_location)

    subset = df[(loc_series == loc_key) & (df["category"].astype(str) == category)]
    same_area_cat = len(subset)
    if same_area_cat == 0 or "created_at" not in subset.columns:
        return {"same_area_cat": same_area_cat, "recent_48h": 0, "recent_7d": 0}

    now = reference_time or datetime.now()
    timestamps = pd.to_datetime(subset["created_at"], errors="coerce").dropna()
    recent_48h = int((timestamps >= (now - timedelta(hours=48))).sum())
    recent_7d = int((timestamps >= (now - timedelta(days=7))).sum())
    return {
        "same_area_cat": same_area_cat,
        "recent_48h": recent_48h,
        "recent_7d": recent_7d,
    }


def calculate_risk(
    problem: str,
    category: str,
    location: str = "",
    similar_count: int = 0,
    existing_reports: Optional[pd.DataFrame] = None,
    reference_time: Optional[datetime] = None,
) -> RiskAssessment:
    """Calculate a transparent 0-100 risk score and severity level."""
    cleaned = basic_clean(problem)
    meta = get_category_metadata(category)
    factors: List[RiskFactor] = []

    # 1. Category hazard baseline
    base_points = meta.base_risk
    factors.append(
        RiskFactor(
            factor="Category baseline",
            points=base_points,
            detail=f"'{category}' carries a baseline civic hazard weight of {base_points}.",
        )
    )

    # 2. Critical & moderate textual indicators
    crit_hits = [w for w in _CRITICAL_INDICATORS if w in cleaned]
    mod_hits = [w for w in _MODERATE_INDICATORS if w in cleaned]

    crit_points = min(len(crit_hits) * 9, 27)
    if crit_points > 0:
        factors.append(
            RiskFactor(
                factor="High-severity indicators",
                points=crit_points,
                detail=f"Matched urgent terms: {', '.join(crit_hits[:5])}.",
            )
        )

    mod_points = min(len(mod_hits) * 4, 12)
    if mod_points > 0:
        factors.append(
            RiskFactor(
                factor="Scale / persistence cues",
                points=mod_points,
                detail=f"Matched severity modifiers: {', '.join(mod_hits[:5])}.",
            )
        )

    # 3. Public safety & vulnerable-group exposure
    vuln_hits = [w for w in _VULNERABLE_CONTEXT_TERMS if w in cleaned]
    safety_points = 0
    if meta.safety_critical:
        safety_points += 5
    if vuln_hits:
        safety_points += 5
    if safety_points > 0:
        detail_parts = []
        if meta.safety_critical:
            detail_parts.append("safety-sensitive category")
        if vuln_hits:
            detail_parts.append(f"sensitive context ({', '.join(vuln_hits[:4])})")
        factors.append(
            RiskFactor(
                factor="Public safety exposure",
                points=safety_points,
                detail="Elevated exposure due to " + " and ".join(detail_parts) + ".",
            )
        )

    # 4. Similar complaint cluster density
    sim_points = min(max(int(similar_count), 0) * 3, 12)
    if sim_points > 0:
        factors.append(
            RiskFactor(
                factor="Related complaints",
                points=sim_points,
                detail=f"{similar_count} textually related report(s) found in community records.",
            )
        )

    # 5. Area recurrence & 6. Temporal surge
    counts = _count_recent_area_reports(
        existing_reports=existing_reports,
        location=location,
        category=category,
        reference_time=reference_time,
    )
    prior_same_area = counts["same_area_cat"]
    if prior_same_area >= 4:
        rec_points = 15
    elif prior_same_area >= 2:
        rec_points = 10
    elif prior_same_area == 1:
        rec_points = 5
    else:
        rec_points = 0

    if rec_points > 0:
        factors.append(
            RiskFactor(
                factor="Area recurrence",
                points=rec_points,
                detail=f"{prior_same_area} prior report(s) for '{category}' in the same area.",
            )
        )

    time_points = 0
    if counts["recent_48h"] >= 2:
        time_points = 6
        factors.append(
            RiskFactor(
                factor="Recent 48-hour surge",
                points=time_points,
                detail=f"{counts['recent_48h']} similar area reports arrived within the last 48 hours.",
            )
        )
    elif counts["recent_7d"] >= 2:
        time_points = 3
        factors.append(
            RiskFactor(
                factor="7-day cluster trend",
                points=time_points,
                detail=f"{counts['recent_7d']} similar area reports arrived within the last 7 days.",
            )
        )

    total_score = min(sum(f.points for f in factors), 100)

    if total_score >= 75:
        severity = "Critical"
    elif total_score >= 55:
        severity = "High"
    elif total_score >= 38:
        severity = "Medium"
    else:
        severity = "Low"

    priority_label = get_priority_label(severity)
    factor_summary = "; ".join(f"{f.factor} (+{f.points})" for f in factors)
    explanation = (
        f"Risk score {total_score}/100 ({severity} severity, {priority_label} priority). "
        f"Contributing factors: {factor_summary}."
    )

    return RiskAssessment(
        score=total_score,
        severity=severity,
        priority_label=priority_label,
        factors=factors,
        explanation=explanation,
    )
