"""CivicPulse AI — Intelligent Civic Problem Detection & Community Analytics Platform."""

from __future__ import annotations

import html
import json
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from civicpulse.database import (
    DEFAULT_DB_PATH,
    init_and_migrate_db,
    load_reports,
    save_report,
    update_report_category,
)
from civicpulse.geo_utils import split_geo_availability, validate_coordinates
from civicpulse.ml_pipeline import (
    CivicComplaintClassifier,
    PredictionResult,
    load_or_train_model,
    train_and_evaluate,
)
from civicpulse.preprocessing import format_location_display, is_meaningful_complaint, normalize_location
from civicpulse.risk_engine import RiskAssessment, calculate_risk, get_priority_label
from civicpulse.similarity_engine import (
    detect_duplicate_submission,
    find_similar_reports,
    identify_hotspots,
    summarize_area_risk,
)
from civicpulse.taxonomy import ALL_CATEGORIES, FALLBACK_CATEGORY, TAXONOMY, get_category_metadata
from civicpulse.ui_styles import (
    SEVERITY_COLORS,
    inject_custom_css,
    render_kpi_card,
    render_page_header,
    render_severity_badge,
)

st.set_page_config(
    page_title="CivicPulse AI | Civic Problem Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
init_and_migrate_db(DEFAULT_DB_PATH)


@st.cache_resource(show_spinner="Loading CivicPulse AI classification model...")
def get_classifier_bundle() -> tuple[CivicComplaintClassifier, Dict[str, Any]]:
    return load_or_train_model()


classifier, eval_report = get_classifier_bundle()


def _confidence_badge_html(level: str, confidence: float, needs_review: bool) -> str:
    if needs_review or level == "Low":
        bg, border, text = "rgba(217, 119, 6, 0.14)", "#D97706", "#F59E0B"
        label = f"Needs Review ({confidence:.1f}%)"
    elif level == "Moderate":
        bg, border, text = "rgba(37, 99, 235, 0.14)", "#2563EB", "#3B82F6"
        label = f"Moderate ({confidence:.1f}%)"
    else:
        bg, border, text = "rgba(22, 163, 74, 0.14)", "#16A34A", "#22C55E"
        label = f"High ({confidence:.1f}%)"
    return (
        f'<span class="cp-badge" style="background:{bg};border-color:{border};color:{text};">'
        f"{html.escape(label)}</span>"
    )


def _render_analysis_details(
    prediction: PredictionResult,
    risk: RiskAssessment,
    similar_df: pd.DataFrame,
    same_area_count: int,
    assigned_category: str,
) -> None:
    """Display explainable AI insights, risk factor breakdown, and related issues."""
    st.markdown('<div class="cp-section-title">Explainable AI & Risk Breakdown</div>', unsafe_allow_html=True)
    xai_col, risk_col = st.columns(2)

    with xai_col:
        with st.container(border=True):
            st.markdown("**Classification Reasoning**")
            st.write(prediction.explanation)

            if prediction.top_features:
                st.caption("Most influential terms recognized by Logistic Regression:")
                chips = "".join(
                    f'<span class="cp-chip">{html.escape(term)} (+{weight:.2f})</span>'
                    for term, weight in prediction.top_features
                )
                st.markdown(chips, unsafe_allow_html=True)

            if prediction.top_candidates:
                st.caption("Top candidate categories (model probability):")
                cand_df = pd.DataFrame(
                    prediction.top_candidates, columns=["Candidate Category", "Probability (%)"]
                )
                st.dataframe(cand_df, width="stretch", hide_index=True)

            st.caption(
                f"Training corpus nearest pattern similarity: {prediction.max_train_similarity:.2f} "
                f"(nearest pattern: {prediction.neighbor_category})."
            )

    with risk_col:
        with st.container(border=True):
            st.markdown("**Risk & Severity Calculation**")
            st.write(
                f"Risk score **{risk.score}/100** is computed independently of model confidence "
                "using category hazard weight, description severity indicators, safety exposure, "
                "similar reports, area recurrence, and recent time-window clusters."
            )
            factor_rows = [
                {
                    "Risk Factor": f.factor,
                    "Points": f"+{f.points}",
                    "Observed Evidence": f.detail,
                }
                for f in risk.factors
            ]
            st.dataframe(pd.DataFrame(factor_rows), width="stretch", hide_index=True)

    st.markdown('<div class="cp-section-title">Community Context & Area Signals</div>', unsafe_allow_html=True)
    sim_col, area_col = st.columns(2)

    with sim_col:
        with st.container(border=True):
            st.markdown("**Similar Previously Submitted Complaints**")
            if similar_df.empty:
                st.info(
                    "No textually related prior complaints were found. "
                    "Future submissions will automatically be compared against this record."
                )
            else:
                st.write(
                    f"Found **{len(similar_df)}** related report(s) via TF-IDF cosine similarity "
                    "(listed as community context, not proof of the same incident)."
                )
                sim_display = similar_df[
                    ["problem", "location", "category", "severity", "similarity", "same_area", "created_at"]
                ].copy()
                sim_display["similarity"] = (sim_display["similarity"] * 100).round(1).astype(str) + "%"
                sim_display["same_area"] = sim_display["same_area"].map(lambda v: "Yes" if v else "No")
                sim_display.columns = [
                    "Description",
                    "Area",
                    "Category",
                    "Severity",
                    "Match",
                    "Same Area",
                    "Reported At",
                ]
                st.dataframe(sim_display, width="stretch", hide_index=True)

    with area_col:
        with st.container(border=True):
            st.markdown("**Recurring Problem & Hotspot Signal**")
            if same_area_count >= 4:
                st.error(
                    f"Strong recurring cluster: **{same_area_count} reports** for "
                    f"**{assigned_category}** in this area."
                )
                st.caption(
                    "Advisory: High-frequency community cluster detected. Treat as an indicator "
                    "for field inspection, not a verified municipal emergency on its own."
                )
            elif same_area_count == 3:
                st.warning(
                    f"Active hotspot candidate: **{same_area_count} reports** for "
                    f"**{assigned_category}** in this area."
                )
                st.caption(
                    "Advisory: Repeated reports suggest a localized pattern warranting attention."
                )
            elif same_area_count == 2:
                st.warning(
                    f"Early recurring signal: **2 reports** for **{assigned_category}** in this area."
                )
                st.caption("Additional independent reports help confirm whether this is ongoing.")
            else:
                st.success(
                    f"Initial report for **{assigned_category}** in this area (no recurring cluster yet)."
                )


# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================

with st.sidebar:
    st.markdown("### CivicPulse AI")
    st.caption("Civic Problem Intelligence & Analytics")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Report a Problem",
            "Community Dashboard",
            "ML & System Transparency",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    snapshot_df = load_reports(DEFAULT_DB_PATH)
    st.markdown("**Live Registry Snapshot**")
    st.caption(f"Total Stored Reports: **{len(snapshot_df)}**")
    st.caption(f"Supported Categories: **{len(ALL_CATEGORIES)}**")
    heldout = eval_report.get("heldout_evaluation_metrics") or {}
    if heldout:
        st.caption(
            f"Held-Out Accuracy: **{heldout.get('accuracy', 0) * 100:.1f}%** "
            f"(Macro F1: **{heldout.get('macro_f1', 0):.3f}**)"
        )


# ============================================================================
# PAGE 1: REPORT A PROBLEM
# ============================================================================

if page == "Report a Problem":
    render_page_header(
        "Citizen Problem Reporting Portal",
        "Describe a local civic issue below. CivicPulse AI automatically classifies the problem, "
        "assesses risk independently, checks for related reports, and surfaces recurring area signals.",
    )

    with st.form("report_submission_form", clear_on_submit=False):
        problem_input = st.text_area(
            "Problem Description *",
            placeholder=(
                "Example: Deep pothole outside the metro station gate is causing bikes to skid "
                "and slowing morning traffic."
            ),
            height=130,
        )

        col_loc, col_details = st.columns([1, 1])
        with col_loc:
            location_input = st.text_input(
                "Area / Neighborhood *",
                placeholder="Example: Sector 56, Gurugram",
            )
        with col_details:
            details_input = st.text_input(
                "Optional Additional Details (Landmark, Duration, Impact)",
                placeholder="Example: Near Gate 2, ongoing for 4 days",
            )

        with st.expander("Optional: Attach Verified GPS Coordinates (Leave blank if unknown)"):
            coord_col1, coord_col2 = st.columns(2)
            with coord_col1:
                lat_raw = st.text_input("Latitude (-90 to 90)", placeholder="e.g., 28.4265")
            with coord_col2:
                lon_raw = st.text_input("Longitude (-180 to 180)", placeholder="e.g., 77.1025")
            st.caption(
                "CivicPulse never invents coordinates. Leave blank if exact GPS coordinates are unavailable."
            )

        allow_duplicate = st.checkbox(
            "Confirm as a separate occurrence even if a very similar recent report exists in this area",
            value=False,
        )

        submitted = st.form_submit_button("Analyze & Submit Report", type="primary", width="stretch")

    if submitted:
        clean_problem = problem_input.strip()
        clean_location = format_location_display(location_input)
        is_valid_text, invalid_msg = is_meaningful_complaint(clean_problem)

        # Parse optional coordinates safely
        parsed_lat: Optional[float] = None
        parsed_lon: Optional[float] = None
        coord_parse_error = ""
        if lat_raw.strip() or lon_raw.strip():
            try:
                parsed_lat = float(lat_raw.strip()) if lat_raw.strip() else None
                parsed_lon = float(lon_raw.strip()) if lon_raw.strip() else None
                ok_coords, coord_msg = validate_coordinates(parsed_lat, parsed_lon)
                if not ok_coords:
                    coord_parse_error = coord_msg
            except ValueError:
                coord_parse_error = "Latitude and Longitude must be valid decimal numbers."

        if not clean_problem:
            st.warning("Please enter a description of the civic problem.")
        elif not is_valid_text:
            st.warning(f"Please provide a clearer description: {invalid_msg}")
        elif not location_input.strip():
            st.warning("Please enter the area or neighborhood where the issue is located.")
        elif coord_parse_error:
            st.error(coord_parse_error)
        else:
            existing_reports = load_reports(DEFAULT_DB_PATH)
            dup_check = detect_duplicate_submission(
                clean_problem, clean_location, existing_reports
            )

            if dup_check.is_duplicate and not allow_duplicate:
                st.warning(
                    f"Potential duplicate detected ({dup_check.similarity * 100:.0f}% match with "
                    f"Report #{dup_check.existing_id} submitted at {dup_check.existing_created_at}): "
                    f'"{dup_check.existing_problem}". '
                    "If this is a distinct new incident, check the confirmation box above and resubmit."
                )
            else:
                with st.spinner("Running NLP classification, similarity search, and risk assessment..."):
                    full_text_for_nlp = (
                        f"{clean_problem}. {details_input.strip()}"
                        if details_input.strip()
                        else clean_problem
                    )
                    prediction = classifier.predict(full_text_for_nlp)
                    similar_reports = find_similar_reports(
                        clean_problem,
                        existing_reports,
                        location=clean_location,
                        category=prediction.predicted_category,
                    )
                    risk = calculate_risk(
                        full_text_for_nlp,
                        prediction.predicted_category,
                        location=clean_location,
                        similar_count=len(similar_reports),
                        existing_reports=existing_reports,
                    )
                    report_id = save_report(
                        problem=clean_problem,
                        location=clean_location,
                        category=prediction.predicted_category,
                        severity=risk.severity,
                        risk_score=risk.score,
                        db_path=DEFAULT_DB_PATH,
                        additional_details=details_input.strip(),
                        predicted_category=prediction.predicted_category,
                        confidence=prediction.confidence,
                        needs_review=prediction.needs_review,
                        user_corrected=False,
                        risk_breakdown=risk.to_dict(),
                        latitude=parsed_lat,
                        longitude=parsed_lon,
                    )

                st.session_state["last_submission"] = {
                    "report_id": report_id,
                    "problem": clean_problem,
                    "details": details_input.strip(),
                    "location": clean_location,
                    "assigned_category": prediction.predicted_category,
                    "prediction": prediction,
                    "risk": risk,
                    "similar_reports": similar_reports,
                }

    # Display last submitted report & interactive review workflow
    last = st.session_state.get("last_submission")
    if last:
        report_id = last["report_id"]
        prediction: PredictionResult = last["prediction"]
        risk: RiskAssessment = last["risk"]
        assigned_category: str = last["assigned_category"]
        similar_reports: pd.DataFrame = last["similar_reports"]

        updated_reports = load_reports(DEFAULT_DB_PATH)
        loc_key = normalize_location(last["location"])
        same_area_count = int(
            (
                (updated_reports["normalized_location"] == loc_key)
                & (updated_reports["category"] == assigned_category)
            ).sum()
        )

        st.success(
            f"Report **#{report_id}** recorded for **{last['location']}**. "
            "Thank you for contributing to community problem tracking."
        )

        # KPI Summary Strip
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Assigned Category",
                assigned_category,
                f"Dept: {get_category_metadata(assigned_category).department}",
            )
        with k2:
            render_kpi_card(
                "Model Confidence",
                f"{prediction.confidence:.1f}%",
                f"Status: {prediction.confidence_level}"
                + (" (Review requested)" if prediction.needs_review else ""),
            )
        with k3:
            render_kpi_card(
                "Severity & Priority",
                f"{risk.severity} ({risk.priority_label})",
                "Based on multi-factor risk model",
            )
        with k4:
            render_kpi_card(
                "Risk Score",
                f"{risk.score} / 100",
                f"{same_area_count} report(s) in this area",
            )

        st.markdown("")
        badge_html = (
            f"Confidence: {_confidence_badge_html(prediction.confidence_level, prediction.confidence, prediction.needs_review)} "
            f"&nbsp;&nbsp; Severity: {render_severity_badge(risk.severity)}"
        )
        st.markdown(badge_html, unsafe_allow_html=True)
        st.markdown("")

        # Uncertain / fallback review workflow
        if prediction.needs_review or prediction.is_fallback:
            st.warning(
                "The AI model has low confidence or detected an unfamiliar description. "
                "Please confirm or select the most accurate category below so community analytics stay accurate."
            )

        with st.expander(
            "Review or Correct Assigned Category",
            expanded=(prediction.needs_review or prediction.is_fallback),
        ):
            default_idx = (
                ALL_CATEGORIES.index(assigned_category)
                if assigned_category in ALL_CATEGORIES
                else ALL_CATEGORIES.index(FALLBACK_CATEGORY)
            )
            chosen_cat = st.selectbox(
                "Select Category",
                ALL_CATEGORIES,
                index=default_idx,
                key=f"review_select_{report_id}",
            )
            if st.button("Update Report Category", key=f"review_btn_{report_id}"):
                full_txt = (
                    f"{last['problem']}. {last['details']}" if last["details"] else last["problem"]
                )
                prior_df = updated_reports[updated_reports["id"] != report_id]
                new_risk = calculate_risk(
                    full_txt,
                    chosen_cat,
                    location=last["location"],
                    similar_count=len(similar_reports),
                    existing_reports=prior_df,
                )
                update_report_category(
                    report_id=report_id,
                    new_category=chosen_cat,
                    new_severity=new_risk.severity,
                    new_risk_score=new_risk.score,
                    new_risk_breakdown=new_risk.to_dict(),
                    db_path=DEFAULT_DB_PATH,
                )
                last["assigned_category"] = chosen_cat
                last["risk"] = new_risk
                st.session_state["last_submission"] = last
                st.rerun()

        _render_analysis_details(
            prediction=prediction,
            risk=risk,
            similar_df=similar_reports,
            same_area_count=same_area_count,
            assigned_category=assigned_category,
        )


# ============================================================================
# PAGE 2: COMMUNITY DASHBOARD
# ============================================================================

elif page == "Community Dashboard":
    render_page_header(
        "Community Problem Analytics Dashboard",
        "Monitor reported civic issues, severity distribution, emerging area hotspots, "
        "and temporal complaint trends across your community.",
    )

    reports = load_reports(DEFAULT_DB_PATH)

    if reports.empty:
        st.info(
            "No civic reports are stored yet. Submit a report on the 'Report a Problem' page "
            "to populate community analytics."
        )
    else:
        # ---- Filters ----
        with st.container(border=True):
            f_col1, f_col2, f_col3, f_col4 = st.columns([1.2, 1.2, 1.0, 1.3])

            area_map: Dict[str, str] = {}
            for raw_area in reports["location"].dropna().astype(str):
                area_map.setdefault(normalize_location(raw_area), format_location_display(raw_area))
            area_options = ["All Areas"] + sorted(area_map.values(), key=str.lower)

            present_cats = sorted(reports["category"].dropna().unique().tolist(), key=str.lower)
            category_options = ["All Categories"] + present_cats

            severity_options = ["Critical", "High", "Medium", "Low"]

            with f_col1:
                selected_area = st.selectbox("Area", area_options)
            with f_col2:
                selected_category = st.selectbox("Category", category_options)
            with f_col3:
                selected_severities = st.multiselect(
                    "Severity",
                    severity_options,
                    default=severity_options,
                )
            with f_col4:
                valid_dates = reports["created_at_dt"].dropna()
                if not valid_dates.empty:
                    min_d = valid_dates.min().date()
                    max_d = valid_dates.max().date()
                    date_range = st.date_input(
                        "Date Range",
                        value=(min_d, max_d),
                        min_value=min_d,
                        max_value=max_d,
                    )
                else:
                    date_range = None

            search_query = st.text_input(
                "Filter by keyword in description or area",
                placeholder="Type keyword (e.g., pothole, electricity, Sector 15)...",
            )

        filtered = reports.copy()
        if selected_area != "All Areas":
            filtered = filtered[
                filtered["normalized_location"] == normalize_location(selected_area)
            ]
        if selected_category != "All Categories":
            filtered = filtered[filtered["category"] == selected_category]
        if selected_severities:
            filtered = filtered[filtered["severity"].isin(selected_severities)]
        else:
            filtered = filtered.iloc[0:0]

        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            start_d, end_d = date_range
            mask_date = (
                filtered["created_at_dt"].isna()
                | (
                    (filtered["created_at_dt"].dt.date >= start_d)
                    & (filtered["created_at_dt"].dt.date <= end_d)
                )
            )
            filtered = filtered[mask_date]

        if search_query.strip():
            q = search_query.strip().lower()
            filtered = filtered[
                filtered["problem"].str.lower().str.contains(q, regex=False)
                | filtered["location"].str.lower().str.contains(q, regex=False)
            ]

        if filtered.empty:
            st.warning("No complaints match the current filter selection. Try broadening your filters.")
        else:
            hotspots_df = identify_hotspots(filtered)
            total_count = len(filtered)
            high_crit_count = int(filtered["severity"].isin(["High", "Critical"]).sum())
            affected_areas = int(filtered["normalized_location"].nunique())
            hotspot_count = len(hotspots_df)
            avg_risk = float(filtered["risk_score"].mean()) if total_count else 0.0

            # ---- KPI Cards ----
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card(
                    "Total Complaints",
                    str(total_count),
                    f"Avg Risk Score: {avg_risk:.1f} / 100",
                )
            with k2:
                pct_hc = (high_crit_count / total_count * 100.0) if total_count else 0.0
                render_kpi_card(
                    "High & Critical Priority",
                    str(high_crit_count),
                    f"{pct_hc:.1f}% of filtered reports",
                )
            with k3:
                render_kpi_card(
                    "Affected Areas",
                    str(affected_areas),
                    "Distinct normalized localities",
                )
            with k4:
                hotspot_areas = int(hotspots_df["location"].nunique()) if not hotspots_df.empty else 0
                render_kpi_card(
                    "Repeated Issues / Hotspots",
                    str(hotspot_count),
                    f"Across {hotspot_areas} area(s) (>= 2 reports)",
                )

            st.markdown("")

            # ---- Charts Row 1: Category & Severity ----
            c1, c2 = st.columns([1.35, 1.0])
            with c1:
                with st.container(border=True):
                    st.markdown("**Category-wise Complaint Distribution**")
                    cat_counts = (
                        filtered["category"]
                        .value_counts()
                        .rename_axis("Category")
                        .reset_index(name="Complaints")
                        .sort_values("Complaints", ascending=True)
                    )
                    fig_cat = px.bar(
                        cat_counts,
                        x="Complaints",
                        y="Category",
                        orientation="h",
                        color="Complaints",
                        color_continuous_scale="Blues",
                    )
                    fig_cat.update_layout(
                        height=360,
                        margin=dict(l=10, r=15, t=10, b=10),
                        coloraxis_showscale=False,
                        yaxis_title="",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_cat, width="stretch")

            with c2:
                with st.container(border=True):
                    st.markdown("**Severity Distribution**")
                    sev_order = ["Low", "Medium", "High", "Critical"]
                    sev_counts = (
                        filtered["severity"]
                        .value_counts()
                        .reindex(sev_order, fill_value=0)
                        .rename_axis("Severity")
                        .reset_index(name="Complaints")
                    )
                    fig_sev = px.pie(
                        sev_counts,
                        names="Severity",
                        values="Complaints",
                        hole=0.52,
                        color="Severity",
                        color_discrete_map={
                            "Low": "#16A34A",
                            "Medium": "#D97706",
                            "High": "#EA580C",
                            "Critical": "#DC2626",
                        },
                    )
                    fig_sev.update_layout(
                        height=360,
                        margin=dict(l=10, r=10, t=10, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_sev, width="stretch")

            # ---- Charts Row 2: Area Distribution & Time Trend ----
            c3, c4 = st.columns(2)
            with c3:
                with st.container(border=True):
                    st.markdown("**Area-wise Complaint Distribution (Top 12)**")
                    area_sev = (
                        filtered.groupby(["location", "severity"], as_index=False)
                        .agg(Complaints=("id", "count"))
                    )
                    top_areas = (
                        filtered["location"].value_counts().head(12).index.tolist()
                    )
                    area_sev = area_sev[area_sev["location"].isin(top_areas)]
                    fig_area = px.bar(
                        area_sev,
                        x="location",
                        y="Complaints",
                        color="severity",
                        color_discrete_map={
                            "Low": "#16A34A",
                            "Medium": "#D97706",
                            "High": "#EA580C",
                            "Critical": "#DC2626",
                        },
                        category_orders={"location": top_areas, "severity": ["Low", "Medium", "High", "Critical"]},
                    )
                    fig_area.update_layout(
                        height=340,
                        margin=dict(l=10, r=10, t=10, b=10),
                        xaxis_title="Area",
                        legend_title="Severity",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_area, width="stretch")

            with c4:
                with st.container(border=True):
                    st.markdown("**Complaint Trends Over Time**")
                    dated = filtered.dropna(subset=["created_at_dt"]).copy()
                    if dated.empty:
                        st.info("No valid timestamps available for trend analysis.")
                    else:
                        dated["date"] = dated["created_at_dt"].dt.date
                        trend = (
                            dated.groupby("date", as_index=False)
                            .agg(Complaints=("id", "count"), Avg_Risk=("risk_score", "mean"))
                            .sort_values("date")
                        )
                        fig_trend = go.Figure()
                        fig_trend.add_trace(
                            go.Bar(
                                x=trend["date"],
                                y=trend["Complaints"],
                                name="Complaints",
                                marker_color="#2563EB",
                            )
                        )
                        fig_trend.add_trace(
                            go.Scatter(
                                x=trend["date"],
                                y=trend["Avg_Risk"].round(1),
                                name="Avg Risk Score",
                                yaxis="y2",
                                mode="lines+markers",
                                line=dict(color="#EA580C", width=2),
                            )
                        )
                        fig_trend.update_layout(
                            height=340,
                            margin=dict(l=10, r=10, t=10, b=10),
                            yaxis=dict(title="Complaints"),
                            yaxis2=dict(
                                title="Avg Risk",
                                overlaying="y",
                                side="right",
                                range=[0, 100],
                            ),
                            legend=dict(orientation="h", y=1.12),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig_trend, width="stretch")

            # ---- Geographic & Area Risk Intelligence ----
            with st.container(border=True):
                st.markdown("**Geographic & Spatial Breakdown**")
                geo_df, text_only_df = split_geo_availability(filtered)

                if not geo_df.empty:
                    st.caption(
                        f"Showing **{len(geo_df)}** report(s) with verified GPS coordinates. "
                        + (
                            f"**{len(text_only_df)}** text-only report(s) lack coordinates and are summarized by area below."
                            if not text_only_df.empty
                            else ""
                        )
                    )
                    fig_map = px.scatter_map(
                        geo_df,
                        lat="latitude",
                        lon="longitude",
                        color="severity",
                        size="risk_score",
                        hover_name="location",
                        hover_data={
                            "category": True,
                            "risk_score": True,
                            "problem": True,
                            "latitude": False,
                            "longitude": False,
                        },
                        color_discrete_map={
                            "Low": "#16A34A",
                            "Medium": "#D97706",
                            "High": "#EA580C",
                            "Critical": "#DC2626",
                        },
                        zoom=10,
                        height=380,
                        map_style="carto-positron",
                    )
                    fig_map.update_layout(margin=dict(l=0, r=0, t=0, b=0))
                    st.plotly_chart(fig_map, width="stretch")
                else:
                    st.info(
                        f"Exact latitude/longitude coordinates are unavailable for all {len(text_only_df)} "
                        "filtered report(s) (text-only area names). CivicPulse never fabricates coordinates; "
                        "the interactive map activates automatically when users supply GPS coordinates. "
                        "Below is an interactive Area Exposure Matrix instead."
                    )

                area_summary = summarize_area_risk(filtered)
                if not area_summary.empty:
                    fig_tree = px.treemap(
                        area_summary,
                        path=["area"],
                        values="total_reports",
                        color="avg_risk",
                        color_continuous_scale="YlOrRd",
                        range_color=[20, 85],
                        hover_data=["categories_affected", "high_critical_reports"],
                    )
                    fig_tree.update_layout(
                        height=280,
                        margin=dict(l=5, r=5, t=10, b=5),
                        coloraxis_colorbar_title="Avg Risk",
                        paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_tree, width="stretch")

            # ---- Hotspots & Priority Queue ----
            h_col, p_col = st.columns(2)
            with h_col:
                with st.container(border=True):
                    st.markdown("**Emerging Hotspots & Repeated Problems**")
                    if hotspots_df.empty:
                        st.info("No repeated area-category clusters (>= 2 reports) in current selection.")
                    else:
                        st.caption(
                            "Hotspots reflect repeated citizen complaints in an area and should be "
                            "verified before classification as confirmed real-world emergencies."
                        )
                        disp_hs = hotspots_df[
                            [
                                "location",
                                "category",
                                "reports",
                                "unique_descriptions",
                                "max_risk",
                                "hotspot_stage",
                            ]
                        ].copy()
                        disp_hs.columns = [
                            "Area",
                            "Category",
                            "Reports",
                            "Distinct Texts",
                            "Max Risk",
                            "Hotspot Stage",
                        ]
                        st.dataframe(disp_hs, width="stretch", hide_index=True)

            with p_col:
                with st.container(border=True):
                    st.markdown("**Most Frequently Reported Problem Categories**")
                    freq_df = (
                        filtered.groupby("category", as_index=False)
                        .agg(
                            Reports=("id", "count"),
                            Avg_Risk=("risk_score", "mean"),
                            Areas=("normalized_location", "nunique"),
                        )
                        .sort_values(["Reports", "Avg_Risk"], ascending=[False, False])
                    )
                    freq_df["Avg_Risk"] = freq_df["Avg_Risk"].round(1)
                    freq_df.columns = ["Category", "Reports", "Avg Risk", "Areas"]
                    st.dataframe(freq_df.head(10), width="stretch", hide_index=True)

            # ---- High / Critical Attention & Recent Complaints ----
            with st.container(border=True):
                st.markdown("**High & Critical Priority Queue**")
                attention = (
                    filtered[filtered["severity"].isin(["High", "Critical"])]
                    .sort_values(["risk_score", "created_at"], ascending=[False, False])
                    .head(15)
                )
                if attention.empty:
                    st.success("No complaints in the filtered view are currently marked High or Critical.")
                else:
                    att_disp = attention[
                        ["id", "problem", "location", "category", "severity", "risk_score", "created_at"]
                    ].copy()
                    att_disp.columns = [
                        "ID",
                        "Description",
                        "Area",
                        "Category",
                        "Severity",
                        "Risk Score",
                        "Reported At",
                    ]
                    st.dataframe(att_disp, width="stretch", hide_index=True)

            with st.container(border=True):
                top_bar1, top_bar2 = st.columns([3, 1])
                with top_bar1:
                    st.markdown("**Recent Community Complaints**")
                with top_bar2:
                    csv_bytes = filtered.drop(columns=["created_at_dt"], errors="ignore").to_csv(
                        index=False
                    ).encode("utf-8")
                    st.download_button(
                        "Export Filtered CSV",
                        data=csv_bytes,
                        file_name="civicpulse_filtered_reports.csv",
                        mime="text/csv",
                        width="stretch",
                    )

                recent_disp = filtered[
                    [
                        "id",
                        "problem",
                        "location",
                        "category",
                        "confidence",
                        "severity",
                        "risk_score",
                        "needs_review",
                        "created_at",
                    ]
                ].head(50).copy()
                recent_disp["confidence"] = recent_disp["confidence"].map(
                    lambda v: f"{v:.1f}%" if pd.notna(v) else "Legacy"
                )
                recent_disp["needs_review"] = recent_disp["needs_review"].map(
                    lambda v: "Review" if int(v) == 1 else "Verified"
                )
                recent_disp.columns = [
                    "ID",
                    "Description",
                    "Area",
                    "Category",
                    "Confidence",
                    "Severity",
                    "Risk",
                    "Review",
                    "Reported At",
                ]
                st.dataframe(recent_disp, width="stretch", hide_index=True)


# ============================================================================
# PAGE 3: ML & SYSTEM TRANSPARENCY
# ============================================================================

elif page == "ML & System Transparency":
    render_page_header(
        "ML Pipeline Evaluation & System Transparency",
        "Inspect measured classification metrics across all 19 trained civic categories, "
        "out-of-distribution safety checks, and interactive model testing.",
    )

    retrain_col1, retrain_col2 = st.columns([3, 1])
    with retrain_col1:
        st.caption(
            f"Architecture: `{eval_report.get('model_architecture', 'TF-IDF + Logistic Regression')}` | "
            f"Last evaluated: `{eval_report.get('generated_at', 'N/A')}`"
        )
    with retrain_col2:
        if st.button("Retrain & Re-evaluate", width="stretch"):
            with st.spinner("Training model and computing validation + held-out metrics..."):
                new_clf, new_rep = train_and_evaluate()
                get_classifier_bundle.clear()
                classifier, eval_report = new_clf, new_rep
            st.success("Model retrained and evaluation report updated.")
            st.rerun()

    val_m = eval_report.get("validation_split_metrics", {})
    eval_m = eval_report.get("heldout_evaluation_metrics", {})
    ood_m = eval_report.get("ood_probe_evaluation", {})

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Validation Accuracy (80/20)",
            f"{val_m.get('accuracy', 0) * 100:.2f}%",
            f"Macro F1: {val_m.get('macro_f1', 0):.3f} (n={val_m.get('sample_count', 0)})",
        )
    with k2:
        render_kpi_card(
            "Held-Out Eval Accuracy",
            f"{eval_m.get('accuracy', 0) * 100:.2f}%",
            f"Unseen set (n={eval_m.get('sample_count', 0)})",
        )
    with k3:
        render_kpi_card(
            "Held-Out Macro P / R / F1",
            f"{eval_m.get('macro_f1', 0):.3f}",
            f"P: {eval_m.get('macro_precision', 0):.3f} | R: {eval_m.get('macro_recall', 0):.3f}",
        )
    with k4:
        render_kpi_card(
            "OOD Fallback Safety",
            f"{ood_m.get('handled_safely', 0)} / {ood_m.get('total_probes', 0)}",
            "Unrelated inputs gated safely",
        )

    st.markdown("")
    tab_eval, tab_val, tab_sandbox = st.tabs(
        ["Held-Out Evaluation Metrics", "80/20 Validation Split", "Live Classifier Sandbox"]
    )

    def _render_metrics_tab(metrics: Dict[str, Any], title_prefix: str) -> None:
        if not metrics:
            st.info("No evaluation metrics available.")
            return
        m_col1, m_col2 = st.columns([1.05, 1.25])
        with m_col1:
            st.markdown(f"**{title_prefix}: Per-Category Performance**")
            per_cat = pd.DataFrame(metrics.get("per_category", []))
            if not per_cat.empty:
                per_cat.columns = ["Category", "Precision", "Recall", "F1-Score", "Support"]
                st.dataframe(per_cat, width="stretch", height=480, hide_index=True)

        with m_col2:
            st.markdown(f"**{title_prefix}: Confusion Matrix**")
            cm = metrics.get("confusion_matrix", [])
            labels = metrics.get("labels", [])
            if cm and labels:
                fig_cm = px.imshow(
                    cm,
                    x=labels,
                    y=labels,
                    text_auto=True,
                    color_continuous_scale="Blues",
                    aspect="auto",
                )
                fig_cm.update_layout(
                    height=520,
                    xaxis_title="Predicted Category",
                    yaxis_title="True Category",
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                fig_cm.update_xaxes(tickangle=45)
                st.plotly_chart(fig_cm, width="stretch")

    with tab_eval:
        _render_metrics_tab(eval_m, "Independent Held-Out Set")

        if ood_m.get("details"):
            st.markdown("**Out-of-Distribution (OOD) / Unrelated Input Probe Results**")
            ood_df = pd.DataFrame(ood_m["details"])[
                [
                    "input",
                    "predicted_category",
                    "raw_top_category",
                    "confidence",
                    "max_train_similarity",
                    "handled_safely",
                ]
            ]
            ood_df.columns = [
                "Probe Input",
                "Final Category",
                "Raw Model Top",
                "Confidence %",
                "Max Train Sim",
                "Safe Gate",
            ]
            st.dataframe(ood_df, width="stretch", hide_index=True)

    with tab_val:
        _render_metrics_tab(val_m, "Stratified 80/20 Split")

    with tab_sandbox:
        st.markdown("**Test the Classifier & Risk Engine (No Database Write)**")
        sample_text = st.text_area(
            "Enter any complaint or non-civic text to inspect model behavior",
            placeholder="Try: 'live electric wire snapped near school gate' or 'hug pathhole' or 'my laptop froze'",
            height=100,
        )
        sample_area = st.text_input("Optional Area Name", value="Sector 15")
        if st.button("Run Diagnostic Analysis", type="primary"):
            if not sample_text.strip():
                st.warning("Enter sample text first.")
            else:
                pred = classifier.predict(sample_text)
                cur_df = load_reports(DEFAULT_DB_PATH)
                sims = find_similar_reports(
                    sample_text, cur_df, location=sample_area, category=pred.predicted_category
                )
                rsk = calculate_risk(
                    sample_text,
                    pred.predicted_category,
                    location=sample_area,
                    similar_count=len(sims),
                    existing_reports=cur_df,
                )
                s1, s2, s3 = st.columns(3)
                with s1:
                    render_kpi_card("Predicted Category", pred.predicted_category, pred.confidence_level)
                with s2:
                    render_kpi_card("Confidence", f"{pred.confidence:.1f}%", f"Needs review: {pred.needs_review}")
                with s3:
                    render_kpi_card("Risk & Severity", f"{rsk.score} / 100", rsk.severity)
                st.markdown("")
                _render_analysis_details(
                    prediction=pred,
                    risk=rsk,
                    similar_df=sims,
                    same_area_count=0,
                    assigned_category=pred.predicted_category,
                )
