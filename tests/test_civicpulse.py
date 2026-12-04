"""Automated test suite for CivicPulse AI."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from civicpulse.database import (
    DEFAULT_DB_PATH,
    init_and_migrate_db,
    load_reports,
    query_reports,
    save_report,
    update_report_category,
)
from civicpulse.geo_utils import split_geo_availability, validate_coordinates
from civicpulse.ml_pipeline import CivicComplaintClassifier, load_or_train_model
from civicpulse.risk_engine import calculate_risk
from civicpulse.similarity_engine import (
    detect_duplicate_submission,
    find_similar_reports,
    identify_hotspots,
)
from civicpulse.taxonomy import ALL_CATEGORIES, FALLBACK_CATEGORY, TRAINED_CATEGORIES


@pytest.fixture(scope="module")
def classifier() -> CivicComplaintClassifier:
    clf, _ = load_or_train_model()
    return clf


def test_taxonomy_has_all_19_civic_categories_plus_fallback() -> None:
    expected_19 = {
        "Road / Pothole",
        "Streetlight",
        "Garbage / Waste",
        "Waterlogging / Drainage",
        "Water Supply",
        "Traffic",
        "Public Safety",
        "Air Pollution",
        "Noise Pollution",
        "Sewage Problems",
        "Electricity Problems",
        "Public Infrastructure Damage",
        "Public Transport",
        "Stray Animals",
        "Public Sanitation",
        "Illegal Dumping",
        "Park and Green Space Maintenance",
        "Footpath / Pedestrian Issues",
        "Construction Hazards",
    }
    assert set(TRAINED_CATEGORIES) == expected_19
    assert len(TRAINED_CATEGORIES) == 19
    assert FALLBACK_CATEGORY in ALL_CATEGORIES
    assert len(ALL_CATEGORIES) == 20


@pytest.mark.parametrize(
    "text,expected_category",
    [
        ("Too much noise in my area", "Noise Pollution"),
        ("Loud music at night", "Noise Pollution"),
        ("There is too much noise in my area", "Noise Pollution"),
        ("Loud music is disturbing everyone at night", "Noise Pollution"),
        ("Huge potholes on the main road", "Road / Pothole"),
        ("There is a hug pathhole near the metro gate", "Road / Pothole"),
        ("Garbage is lying everywhere", "Garbage / Waste"),
        ("No water supply since yesterday", "Water Supply"),
        ("Streetlights are not working", "Streetlight"),
        ("Drainage is overflowing", "Waterlogging / Drainage"),
        ("There is no electricity", "Electricity Problems"),
        ("Heavy traffic congestion", "Traffic"),
        ("There are stray dogs creating problems", "Stray Animals"),
        ("Sewer manhole is overflowing with black wastewater on the street", "Sewage Problems"),
        ("Thick smoke from open plastic burning choking residents", "Air Pollution"),
        ("Unbarricaded deep excavation pit near school without cones", "Construction Hazards"),
        ("Children's swings and benches in the park are broken and rusty", "Park and Green Space Maintenance"),
        ("City buses skipped three scheduled morning departures", "Public Transport"),
        ("Broken sidewalk tiles forcing pedestrians onto busy road", "Footpath / Pedestrian Issues"),
    ],
)
def test_sample_complaint_classification(
    classifier: CivicComplaintClassifier, text: str, expected_category: str
) -> None:
    res = classifier.predict(text)
    assert res.predicted_category == expected_category
    assert res.confidence > 0
    assert res.explanation
    assert len(res.top_candidates) >= 1


@pytest.mark.parametrize(
    "unrelated_text",
    [
        "My laptop screen keeps flickering after Windows update",
        "The pizza delivery arrived cold and late",
        "How do I reset my online banking password?",
        "asdfghjkl qwerty 12345 !!!",
        "???",
    ],
)
def test_unseen_and_unrelated_complaint_fallback(
    classifier: CivicComplaintClassifier, unrelated_text: str
) -> None:
    res = classifier.predict(unrelated_text)
    assert res.predicted_category == FALLBACK_CATEGORY
    assert res.needs_review is True
    assert res.is_fallback is True


def test_user_category_correction_and_dashboard_filtering(tmp_path: Path) -> None:
    db_file = str(tmp_path / "filter_test.db")
    init_and_migrate_db(db_file)

    # Save a user-corrected Noise Pollution complaint and two unrelated complaints
    noise_id = save_report(
        problem="There is too much noise in my area",
        location="Sector 14",
        category="Noise Pollution",
        severity="Medium",
        risk_score=40,
        db_path=db_file,
        predicted_category="Other / Unclassified",
        confidence=35.0,
        needs_review=False,
        user_corrected=True,
    )
    save_report(
        problem="Huge potholes on the main road",
        location="Sector 14",
        category="Road / Pothole",
        severity="High",
        risk_score=58,
        db_path=db_file,
    )
    save_report(
        problem="Garbage is lying everywhere",
        location="Sector 15",
        category="Garbage / Waste",
        severity="Low",
        risk_score=28,
        db_path=db_file,
    )

    # Verify user correction stored properly
    all_df = load_reports(db_file)
    noise_row = all_df[all_df["id"] == noise_id].iloc[0]
    assert noise_row["category"] == "Noise Pollution"
    assert int(noise_row["user_corrected"]) == 1

    # Filtering by Noise Pollution returns ONLY Noise Pollution
    noise_filtered = query_reports(db_path=db_file, category="Noise Pollution")
    assert len(noise_filtered) == 1
    assert set(noise_filtered["category"]) == {"Noise Pollution"}
    assert "Huge potholes" not in noise_filtered["problem"].iloc[0]

    # Filtering by Road / Pothole or Garbage / Waste must NOT include Noise Pollution
    road_filtered = query_reports(db_path=db_file, category="Road / Pothole")
    assert len(road_filtered) == 1
    assert set(road_filtered["category"]) == {"Road / Pothole"}
    assert "noise" not in road_filtered["problem"].iloc[0].lower()

    garbage_filtered = query_reports(db_path=db_file, category="Garbage / Waste")
    assert len(garbage_filtered) == 1
    assert set(garbage_filtered["category"]) == {"Garbage / Waste"}
    assert "noise" not in garbage_filtered["problem"].iloc[0].lower()


def test_existing_25_database_records_preserved() -> None:
    assert Path(DEFAULT_DB_PATH).exists(), "civicpulse.db must exist"
    init_and_migrate_db(DEFAULT_DB_PATH)
    df = load_reports(DEFAULT_DB_PATH)
    assert len(df) >= 25
    # Verify earliest legacy records IDs 1..25 remain intact without duplication
    assert set(range(1, 26)).issubset(set(df["id"].astype(int).tolist()))


def test_risk_calculation_factors_and_independence() -> None:
    now = datetime(2026, 12, 4, 12, 0, 0)
    history = pd.DataFrame(
        [
            {
                "id": 1,
                "problem": "Live electric wire sparking on pole",
                "location": "Sector 14",
                "normalized_location": "sector 14",
                "category": "Electricity Problems",
                "severity": "High",
                "risk_score": 65,
                "created_at": (now - timedelta(hours=6)).strftime("%Y-%m-%d %H:%M:%S"),
            },
            {
                "id": 2,
                "problem": "Transformer sparking near school gate",
                "location": "Sector 14",
                "normalized_location": "sector 14",
                "category": "Electricity Problems",
                "severity": "High",
                "risk_score": 70,
                "created_at": (now - timedelta(hours=18)).strftime("%Y-%m-%d %H:%M:%S"),
            },
        ]
    )

    low_risk = calculate_risk(
        problem="Park lawn grass needs trimming",
        category="Park and Green Space Maintenance",
        location="Sector 99",
        similar_count=0,
        existing_reports=history,
        reference_time=now,
    )
    high_risk = calculate_risk(
        problem="Snapped live electric wire sparking near school causing fire danger",
        category="Electricity Problems",
        location="Sector 14",
        similar_count=2,
        existing_reports=history,
        reference_time=now,
    )

    assert low_risk.severity == "Low"
    assert low_risk.score < 38
    assert high_risk.score > low_risk.score
    assert high_risk.severity in ("High", "Critical")
    factor_names = {f.factor for f in high_risk.factors}
    assert "Area recurrence" in factor_names
    assert "Recent 48-hour surge" in factor_names
    assert "High-severity indicators" in factor_names


def test_similarity_filters_unrelated_and_detects_duplicates() -> None:
    df = pd.DataFrame(
        [
            {
                "id": 1,
                "problem": "Huge pothole near metro station damaging bikes",
                "location": "Sector 56, Gurugram",
                "category": "Road / Pothole",
                "severity": "High",
                "risk_score": 60,
                "created_at": "2026-12-01 10:00:00",
            },
            {
                "id": 2,
                "problem": "Loud DJ music blasting after midnight",
                "location": "Sector 15",
                "category": "Noise Pollution",
                "severity": "Medium",
                "risk_score": 40,
                "created_at": "2026-12-02 23:00:00",
            },
        ]
    )

    sim = find_similar_reports(
        "Deep pothole outside metro station causing flat tires for bikes",
        df,
        location="Sector 56, Gurugram",
        category="Road / Pothole",
    )
    assert not sim.empty
    assert int(sim.iloc[0]["id"]) == 1
    assert 2 not in sim["id"].tolist()

    dup = detect_duplicate_submission(
        "Huge pothole near metro station damaging bikes",
        "sector 56 , gurugram",
        df,
    )
    assert dup.is_duplicate is True
    assert dup.existing_id == 1

    non_dup = detect_duplicate_submission(
        "Streetlight pole is broken near hospital",
        "Sector 56, Gurugram",
        df,
    )
    assert non_dup.is_duplicate is False


def test_hotspot_identification_stages() -> None:
    now = datetime.now()
    rows = [
        {
            "id": idx + 1,
            "problem": f"Distinct waterlogging report #{idx} on main road",
            "location": "Sector 21" if idx % 2 == 0 else "sector 21 ",
            "category": "Waterlogging / Drainage",
            "severity": "High",
            "risk_score": 64,
            "created_at": (now - timedelta(hours=idx + 1)).strftime("%Y-%m-%d %H:%M:%S"),
        }
        for idx in range(4)
    ]
    hotspots = identify_hotspots(pd.DataFrame(rows), reference_time=now)
    assert len(hotspots) == 1
    assert int(hotspots.iloc[0]["reports"]) == 4
    assert hotspots.iloc[0]["hotspot_stage"] == "Confirmed High-Frequency Cluster"
    assert "verify" in hotspots.iloc[0]["advisory_note"].lower()


def test_database_migration_preserves_legacy_rows_and_update(tmp_path: Path) -> None:
    db_file = str(tmp_path / "test_legacy.db")
    conn = sqlite3.connect(db_file)
    conn.execute(
        """
        CREATE TABLE reports (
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
    conn.execute(
        "INSERT INTO reports (problem, location, category, severity, risk_score, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("Legacy pothole", "Sector 15", "Road / Pothole", "Low", 36, "2026-09-18 10:51:04"),
    )
    conn.commit()
    conn.close()

    # Running migration twice must never duplicate existing records
    init_and_migrate_db(db_file)
    init_and_migrate_db(db_file)
    df_after_migration = load_reports(db_file)
    assert len(df_after_migration) == 1
    assert df_after_migration.iloc[0]["problem"] == "Legacy pothole"
    assert df_after_migration.iloc[0]["status"] == "Open"

    new_id = save_report(
        problem="Unfamiliar issue description",
        location="Sector 15",
        category=FALLBACK_CATEGORY,
        severity="Low",
        risk_score=25,
        db_path=db_file,
        predicted_category=FALLBACK_CATEGORY,
        confidence=19.5,
        needs_review=True,
    )
    update_report_category(
        report_id=new_id,
        new_category="Electricity Problems",
        new_severity="High",
        new_risk_score=62,
        db_path=db_file,
    )
    df_updated = load_reports(db_file)
    row = df_updated[df_updated["id"] == new_id].iloc[0]
    assert row["category"] == "Electricity Problems"
    assert int(row["user_corrected"]) == 1
    assert int(row["needs_review"]) == 0


def test_geo_validation_never_invents_coordinates() -> None:
    ok, _ = validate_coordinates(28.45, 77.02)
    assert ok is True
    ok_blank, _ = validate_coordinates(None, None)
    assert ok_blank is True
    bad_half, _ = validate_coordinates(28.45, None)
    assert bad_half is False
    bad_range, _ = validate_coordinates(120.0, 77.0)
    assert bad_range is False

    sample_df = pd.DataFrame(
        [
            {"id": 1, "location": "Sector 15", "latitude": None, "longitude": None},
            {"id": 2, "location": "Sector 56", "latitude": 28.42, "longitude": 77.10},
        ]
    )
    geo_df, text_df = split_geo_availability(sample_df)
    assert len(geo_df) == 1
    assert len(text_df) == 1


def test_streamlit_only_two_pages_and_render_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parent.parent / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception

    # Confirm strictly two pages in sidebar navigation
    nav_options = list(at.sidebar.radio[0].options)
    assert nav_options == ["Report a Problem", "Community Dashboard"]

    # Switch to Community Dashboard and verify clean rendering
    at.sidebar.radio[0].set_value("Community Dashboard").run()
    assert not at.exception
