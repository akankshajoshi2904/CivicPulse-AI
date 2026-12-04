"""CivicPulse AI — Intelligent Civic Problem Reporting & Community Analytics."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from civicpulse.database import (
    DEFAULT_DB_PATH,
    init_and_migrate_db,
    load_reports,
    query_reports,
    save_report,
)
from civicpulse.geo_utils import split_geo_availability, validate_coordinates
from civicpulse.ml_pipeline import (
    CivicComplaintClassifier,
    PredictionResult,
    load_or_train_model,
)
from civicpulse.preprocessing import (
    format_location_display,
    is_meaningful_complaint,
    normalize_location,
)
from civicpulse.risk_engine import RiskAssessment, calculate_risk
from civicpulse.similarity_engine import (
    detect_duplicate_submission,
    find_similar_reports,
    identify_hotspots,
)
from civicpulse.taxonomy import ALL_CATEGORIES, FALLBACK_CATEGORY, get_category_metadata
from civicpulse.ui_styles import (
    inject_custom_css,
    render_kpi_card,
    render_page_header,
    render_severity_badge,
)

st.set_page_config(
    page_title="CivicPulse AI",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
init_and_migrate_db(DEFAULT_DB_PATH)


@st.cache_resource(show_spinner="Loading CivicPulse AI classification model...")
def get_classifier_bundle() -> tuple[CivicComplaintClassifier, Dict[str, Any]]:
    return load_or_train_model()


classifier, _ = get_classifier_bundle()


def _confidence_badge_html(level: str, confidence: float, needs_review: bool) -> str:
    if needs_review or level == "Low":
        bg, border, text = "rgba(217, 119, 6, 0.14)", "#D97706", "#F59E0B"
        label = f"Confirm Recommended ({confidence:.1f}%)"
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


def _render_explainable_details(
    prediction: PredictionResult,
    risk: RiskAssessment,
    similar_df: pd.DataFrame,
    prior_same_area_count: int,
    selected_category: str,
) -> None:
    """Render concise Explainable AI, risk factors, and related-report context."""
    st.markdown('<div class="cp-section-title">Classification Reasoning & Risk Breakdown</div>', unsafe_allow_html=True)
    col_xai, col_risk = st.columns(2)

    with col_xai:
        with st.container(border=True):
            st.markdown("**Why this category was predicted**")
            st.write(prediction.explanation)
            if prediction.top_features:
                st.caption("Influential words/phrases recognized by the model:")
                chips = "".join(
                    f'<span class="cp-chip">{html.escape(term)} (+{weight:.2f})</span>'
                    for term, weight in prediction.top_features
                )
                st.markdown(chips, unsafe_allow_html=True)
            if prediction.top_candidates:
                cand_df = pd.DataFrame(
                    prediction.top_candidates, columns=["Candidate Category", "Probability (%)"]
                )
                st.dataframe(cand_df, width="stretch", hide_index=True)

    with col_risk:
        with st.container(border=True):
            st.markdown("**How Severity & Risk Score are calculated**")
            st.write(
                f"Risk score **{risk.score}/100 ({risk.severity})** is computed independently "
                "from model confidence using category hazard baseline, severity cues, safety exposure, "
                "similar reports, and area recurrence."
            )
            factor_rows = [
                {
                    "Factor": f.factor,
                    "Points": f"+{f.points}",
                    "Evidence": f.detail,
                }
                for f in risk.factors
            ]
            st.dataframe(pd.DataFrame(factor_rows), width="stretch", hide_index=True)

    col_sim, col_area = st.columns(2)
    with col_sim:
        with st.container(border=True):
            st.markdown("**Similar Previously Reported Complaints**")
            if similar_df.empty:
                st.info("No closely related prior complaints found in community records.")
            else:
                sim_disp = similar_df[
                    ["problem", "location", "category", "severity", "similarity", "created_at"]
                ].copy()
                sim_disp["similarity"] = (sim_disp["similarity"] * 100).round(1).astype(str) + "%"
                sim_disp.columns = ["Description", "Area", "Category", "Severity", "Match", "Reported At"]
                st.dataframe(sim_disp, width="stretch", hide_index=True)

    with col_area:
        with st.container(border=True):
            st.markdown("**Area Recurrence Signal**")
            if prior_same_area_count >= 3:
                st.warning(
                    f"Active recurring cluster: **{prior_same_area_count} prior report(s)** for "
                    f"**{selected_category}** in this area. Treated as a local indicator for verification."
                )
            elif prior_same_area_count >= 1:
                st.info(
                    f"**{prior_same_area_count} prior report(s)** for **{selected_category}** "
                    "already recorded in this area."
                )
            else:
                st.success(f"First recorded report for **{selected_category}** in this area.")


# ============================================================================
# SIDEBAR NAVIGATION (EXACTLY TWO PAGES)
# ============================================================================

with st.sidebar:
    st.markdown("### CivicPulse AI")
    st.caption("Civic Problem Reporting & Analytics")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Report a Problem",
            "Community Dashboard",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    snapshot_df = load_reports(DEFAULT_DB_PATH)
    open_snapshot = int(snapshot_df["status"].isin(["Open", "Pending"]).sum()) if not snapshot_df.empty else 0
    st.markdown("**Community Registry**")
    st.caption(f"Total Reports: **{len(snapshot_df)}**")
    st.caption(f"Open / Pending: **{open_snapshot}**")
    st.caption(f"Supported Categories: **{len(ALL_CATEGORIES)}**")


# ============================================================================
# PAGE 1: REPORT A PROBLEM
# ============================================================================

if page == "Report a Problem":
    render_page_header(
        "Report a Problem",
        "Describe a civic issue in plain language. CivicPulse AI predicts the category, "
        "assesses severity, lets you review or edit the category, and stores your confirmed report.",
    )

    if st.session_state.get("submission_success"):
        info = st.session_state["submission_success"]
        st.success(
            f"Report **#{info['id']}** submitted successfully under **{info['category']}** "
            f"for **{info['location']}** (Severity: **{info['severity']}**, Risk Score: **{info['risk_score']}/100**). "
            "It is now reflected on the Community Dashboard."
        )

    with st.container(border=True):
        problem_input = st.text_area(
            "Complaint Description *",
            placeholder=(
                "Example: There is too much noise in my area late at night, "
                "or huge pothole on the main road near the metro gate."
            ),
            height=125,
            key="report_problem_input",
        )

        col_loc, col_det = st.columns(2)
        with col_loc:
            location_input = st.text_input(
                "Location / Area *",
                placeholder="Example: Sector 56, Gurugram",
                key="report_location_input",
            )
        with col_det:
            details_input = st.text_input(
                "Additional Details (Optional)",
                placeholder="Landmark, duration, or affected group",
                key="report_details_input",
            )

        with st.expander("Optional: Attach Verified GPS Coordinates"):
            c_lat, c_lon = st.columns(2)
            with c_lat:
                lat_raw = st.text_input("Latitude (-90 to 90)", key="report_lat_input")
            with c_lon:
                lon_raw = st.text_input("Longitude (-180 to 180)", key="report_lon_input")
            st.caption("Leave blank if exact coordinates are unavailable.")

        analyze_clicked = st.button(
            "Analyze & Preview Classification",
            type="primary",
            width="stretch",
        )

    if analyze_clicked:
        st.session_state.pop("submission_success", None)
        clean_problem = problem_input.strip()
        clean_location = format_location_display(location_input)
        is_valid_text, invalid_msg = is_meaningful_complaint(clean_problem)

        parsed_lat: Optional[float] = None
        parsed_lon: Optional[float] = None
        coord_error = ""
        if lat_raw.strip() or lon_raw.strip():
            try:
                parsed_lat = float(lat_raw.strip()) if lat_raw.strip() else None
                parsed_lon = float(lon_raw.strip()) if lon_raw.strip() else None
                ok_c, msg_c = validate_coordinates(parsed_lat, parsed_lon)
                if not ok_c:
                    coord_error = msg_c
            except ValueError:
                coord_error = "Latitude and Longitude must be valid decimal numbers."

        if not clean_problem:
            st.warning("Please describe the problem before analyzing.")
        elif not is_valid_text:
            st.warning(f"Please provide a clearer description: {invalid_msg}")
        elif not location_input.strip():
            st.warning("Please enter the location or area.")
        elif coord_error:
            st.error(coord_error)
        else:
            full_text = (
                f"{clean_problem}. {details_input.strip()}"
                if details_input.strip()
                else clean_problem
            )
            with st.spinner("Analyzing complaint text and checking local context..."):
                existing_df = load_reports(DEFAULT_DB_PATH)
                prediction = classifier.predict(full_text)
                similar_df = find_similar_reports(
                    clean_problem,
                    existing_df,
                    location=clean_location,
                    category=prediction.predicted_category,
                )
                dup_check = detect_duplicate_submission(
                    clean_problem, clean_location, existing_df
                )

            st.session_state["draft_report"] = {
                "problem": clean_problem,
                "details": details_input.strip(),
                "full_text": full_text,
                "location": clean_location,
                "latitude": parsed_lat,
                "longitude": parsed_lon,
                "prediction": prediction,
                "similar_df": similar_df,
                "dup_check": dup_check,
            }
            # Sync editable dropdown default to the newly predicted category
            st.session_state["draft_category_select"] = (
                prediction.predicted_category
                if prediction.predicted_category in ALL_CATEGORIES
                else FALLBACK_CATEGORY
            )

    draft = st.session_state.get("draft_report")
    if draft:
        prediction: PredictionResult = draft["prediction"]
        existing_df = load_reports(DEFAULT_DB_PATH)
        similar_df: pd.DataFrame = draft["similar_df"]
        dup_check = draft["dup_check"]

        st.markdown('<div class="cp-section-title">Review Prediction & Submit</div>', unsafe_allow_html=True)

        if prediction.needs_review or prediction.is_fallback:
            st.warning(
                "Prediction confidence is modest or the description appears unfamiliar. "
                "Please review and confirm or adjust the category below before submitting."
            )

        with st.container(border=True):
            # Editable category selection using the exact unified taxonomy
            edit_col1, edit_col2 = st.columns([1.4, 1.0])
            with edit_col1:
                selected_category = st.selectbox(
                    "Confirmed Complaint Category (Editable)",
                    options=ALL_CATEGORIES,
                    key="draft_category_select",
                    help="Pre-filled from AI prediction. Change this if another category fits better.",
                )
            with edit_col2:
                st.markdown("**Predicted Category & Confidence**")
                st.markdown(
                    f"**{html.escape(prediction.predicted_category)}** &nbsp; "
                    + _confidence_badge_html(
                        prediction.confidence_level,
                        prediction.confidence,
                        prediction.needs_review,
                    ),
                    unsafe_allow_html=True,
                )
                st.caption(f"Department: {get_category_metadata(selected_category).department}")

            # Recompute risk dynamically for the user's selected category
            risk = calculate_risk(
                draft["full_text"],
                selected_category,
                location=draft["location"],
                similar_count=len(similar_df),
                existing_reports=existing_df,
            )

            loc_key = normalize_location(draft["location"])
            prior_same_area_count = int(
                (
                    (existing_df["normalized_location"] == loc_key)
                    & (existing_df["category"] == selected_category)
                ).sum()
            ) if not existing_df.empty else 0

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_kpi_card("Predicted Category", prediction.predicted_category, "AI model output")
            with m2:
                render_kpi_card("Prediction Confidence", f"{prediction.confidence:.1f}%", prediction.confidence_level)
            with m3:
                render_kpi_card("Severity / Risk Level", risk.severity, f"Priority: {risk.priority_label}")
            with m4:
                render_kpi_card("Risk Score", f"{risk.score} / 100", f"{prior_same_area_count} prior in area")

            st.markdown("")
            st.markdown(f"Severity Badge: {render_severity_badge(risk.severity)}", unsafe_allow_html=True)
            st.markdown("")

            allow_duplicate = True
            if dup_check.is_duplicate:
                st.warning(
                    f"A very similar complaint already exists in **{draft['location']}** "
                    f"(Report **#{dup_check.existing_id}**, {dup_check.similarity * 100:.0f}% match, "
                    f"submitted at {dup_check.existing_created_at}): \"{dup_check.existing_problem}\"."
                )
                allow_duplicate = st.checkbox(
                    "Confirm this is a separate recurring occurrence (not an accidental duplicate)",
                    value=False,
                    key="confirm_duplicate_occurrence",
                )

            submit_clicked = st.button(
                "Submit Complaint",
                type="primary",
                width="stretch",
                disabled=not allow_duplicate,
            )

            if submit_clicked:
                user_corrected = selected_category != prediction.predicted_category
                new_id = save_report(
                    problem=draft["problem"],
                    location=draft["location"],
                    category=selected_category,
                    severity=risk.severity,
                    risk_score=risk.score,
                    db_path=DEFAULT_DB_PATH,
                    additional_details=draft["details"],
                    predicted_category=prediction.predicted_category,
                    confidence=prediction.confidence,
                    needs_review=False,
                    user_corrected=user_corrected,
                    risk_breakdown=risk.to_dict(),
                    latitude=draft["latitude"],
                    longitude=draft["longitude"],
                )
                st.session_state["submission_success"] = {
                    "id": new_id,
                    "category": selected_category,
                    "location": draft["location"],
                    "severity": risk.severity,
                    "risk_score": risk.score,
                }
                st.session_state.pop("draft_report", None)
                st.rerun()

        _render_explainable_details(
            prediction=prediction,
            risk=risk,
            similar_df=similar_df,
            prior_same_area_count=prior_same_area_count,
            selected_category=selected_category,
        )


# ============================================================================
# PAGE 2: COMMUNITY DASHBOARD
# ============================================================================

elif page == "Community Dashboard":
    render_page_header(
        "Community Dashboard",
        "Database-driven analytics of civic complaints, category distributions, severity levels, "
        "and emerging area hotspots.",
    )

    all_reports = load_reports(DEFAULT_DB_PATH)

    if all_reports.empty:
        st.info("No complaints have been submitted yet. Go to 'Report a Problem' to submit the first report.")
    else:
        # ---- Unified Filter Bar ----
        with st.container(border=True):
            f1, f2, f3, f4 = st.columns([1.25, 1.15, 1.1, 1.25])

            # Consistent category taxonomy across form, DB, and dashboard
            extra_legacy_cats = sorted(
                set(all_reports["category"].dropna().astype(str)) - set(ALL_CATEGORIES)
            )
            category_options = ["All Categories"] + ALL_CATEGORIES + extra_legacy_cats

            area_map: Dict[str, str] = {}
            for raw_area in all_reports["location"].dropna().astype(str):
                area_map.setdefault(normalize_location(raw_area), format_location_display(raw_area))
            area_options = ["All Areas"] + sorted(area_map.values(), key=str.lower)

            severity_options = ["Critical", "High", "Medium", "Low"]

            with f1:
                selected_category = st.selectbox("Category", category_options)
            with f2:
                selected_area = st.selectbox("Area", area_options)
            with f3:
                selected_severities = st.multiselect(
                    "Severity",
                    options=severity_options,
                    default=severity_options,
                )
            with f4:
                valid_dates = all_reports["created_at_dt"].dropna()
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

            keyword_query = st.text_input(
                "Keyword Search",
                placeholder="Search description or area (e.g., noise, pothole, Sector 15)...",
            )

        date_from: Optional[str] = None
        date_to: Optional[str] = None
        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            date_from = date_range[0].strftime("%Y-%m-%d")
            date_to = date_range[1].strftime("%Y-%m-%d")

        # Database-driven parameterized SQLite filtering
        filtered = query_reports(
            db_path=DEFAULT_DB_PATH,
            category=selected_category,
            area=selected_area,
            severities=selected_severities,
            date_from=date_from,
            date_to=date_to,
            keyword=keyword_query,
        )

        # ---- KPI Strip (updates with filters) ----
        total_count = len(filtered)
        open_pending_count = (
            int(filtered["status"].isin(["Open", "Pending"]).sum()) if total_count else 0
        )
        high_crit_count = (
            int(filtered["severity"].isin(["High", "Critical"]).sum()) if total_count else 0
        )
        affected_areas = int(filtered["normalized_location"].nunique()) if total_count else 0
        avg_risk = float(filtered["risk_score"].mean()) if total_count else 0.0

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Total Complaints", str(total_count), f"Avg Risk: {avg_risk:.1f} / 100")
        with k2:
            render_kpi_card("Open / Pending", str(open_pending_count), "Active unresolved records")
        with k3:
            pct_hc = (high_crit_count / total_count * 100.0) if total_count else 0.0
            render_kpi_card("High & Critical Priority", str(high_crit_count), f"{pct_hc:.1f}% of filtered view")
        with k4:
            render_kpi_card("Affected Areas", str(affected_areas), "Distinct normalized localities")

        st.markdown("")

        if filtered.empty:
            st.info(
                f"No complaints match the current filters"
                + (f" (Category: '{selected_category}')" if selected_category != "All Categories" else "")
                + ". Try adjusting Category, Area, Severity, Date Range, or Keyword filters."
            )
        else:
            hotspots_df = identify_hotspots(filtered)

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
                        height=350,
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
                    sev_present = [
                        s for s in ["Low", "Medium", "High", "Critical"]
                        if s in filtered["severity"].values
                    ]
                    sev_counts = (
                        filtered["severity"]
                        .value_counts()
                        .reindex(sev_present, fill_value=0)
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
                        height=350,
                        margin=dict(l=10, r=10, t=10, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_sev, width="stretch")

            # ---- Charts Row 2: Area Distribution & Time Trend ----
            c3, c4 = st.columns(2)
            with c3:
                with st.container(border=True):
                    st.markdown("**Area-wise Complaint Distribution**")
                    top_areas = filtered["location"].value_counts().head(12).index.tolist()
                    area_sev = (
                        filtered[filtered["location"].isin(top_areas)]
                        .groupby(["location", "severity"], as_index=False)
                        .agg(Complaints=("id", "count"))
                    )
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
                        category_orders={
                            "location": top_areas,
                            "severity": ["Low", "Medium", "High", "Critical"],
                        },
                    )
                    fig_area.update_layout(
                        height=330,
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
                                name="Avg Risk",
                                yaxis="y2",
                                mode="lines+markers",
                                line=dict(color="#EA580C", width=2),
                            )
                        )
                        fig_trend.update_layout(
                            height=330,
                            margin=dict(l=10, r=10, t=10, b=10),
                            yaxis=dict(title="Complaints"),
                            yaxis2=dict(title="Avg Risk", overlaying="y", side="right", range=[0, 100]),
                            legend=dict(orientation="h", y=1.12),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig_trend, width="stretch")

            # ---- Optional Map (only when coordinates exist) ----
            geo_df, _ = split_geo_availability(filtered)
            if not geo_df.empty:
                with st.container(border=True):
                    st.markdown("**Verified Complaint Map**")
                    st.caption(f"Displaying {len(geo_df)} complaint(s) with user-supplied GPS coordinates.")
                    fig_map = px.scatter_map(
                        geo_df,
                        lat="latitude",
                        lon="longitude",
                        color="severity",
                        size="risk_score",
                        hover_name="location",
                        hover_data={"category": True, "risk_score": True, "problem": True},
                        color_discrete_map={
                            "Low": "#16A34A",
                            "Medium": "#D97706",
                            "High": "#EA580C",
                            "Critical": "#DC2626",
                        },
                        zoom=10,
                        height=350,
                        map_style="carto-positron",
                    )
                    fig_map.update_layout(margin=dict(l=0, r=0, t=0, b=0))
                    st.plotly_chart(fig_map, width="stretch")

            # ---- Hotspots & Most Frequently Reported Problems ----
            h_col, freq_col = st.columns(2)
            with h_col:
                with st.container(border=True):
                    st.markdown("**Emerging Complaint Hotspots**")
                    if hotspots_df.empty:
                        st.info("No repeated area-category clusters (>= 2 reports) in the filtered selection.")
                    else:
                        st.caption(
                            "Hotspots reflect repeated citizen reports in an area and should be "
                            "verified locally before treating as confirmed emergencies."
                        )
                        hs_disp = hotspots_df[
                            ["location", "category", "reports", "max_risk", "hotspot_stage"]
                        ].copy()
                        hs_disp.columns = ["Area", "Category", "Reports", "Max Risk", "Stage"]
                        st.dataframe(hs_disp, width="stretch", hide_index=True)

            with freq_col:
                with st.container(border=True):
                    st.markdown("**Most Frequently Reported Problems**")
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
                    st.dataframe(freq_df, width="stretch", hide_index=True)

            # ---- Recent Complaints Table + CSV Export ----
            with st.container(border=True):
                t_col1, t_col2 = st.columns([3, 1])
                with t_col1:
                    st.markdown("**Recent Complaints**")
                with t_col2:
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
                        "status",
                        "severity",
                        "risk_score",
                        "confidence",
                        "created_at",
                    ]
                ].copy()
                recent_disp["confidence"] = recent_disp["confidence"].map(
                    lambda v: f"{v:.1f}%" if pd.notna(v) else "Legacy"
                )
                recent_disp.columns = [
                    "ID",
                    "Description",
                    "Area",
                    "Category",
                    "Status",
                    "Severity",
                    "Risk Score",
                    "Confidence",
                    "Reported At",
                ]
                st.dataframe(recent_disp, width="stretch", hide_index=True)
