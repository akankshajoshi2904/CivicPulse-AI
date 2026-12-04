"""Clean, modern civic-technology CSS and reusable UI badge helpers."""

from __future__ import annotations

import html
import streamlit as st


SEVERITY_COLORS = {
    "Critical": {"bg": "rgba(220, 38, 38, 0.14)", "border": "#DC2626", "text": "#EF4444"},
    "High": {"bg": "rgba(234, 88, 12, 0.14)", "border": "#EA580C", "text": "#F97316"},
    "Medium": {"bg": "rgba(217, 119, 6, 0.14)", "border": "#D97706", "text": "#F59E0B"},
    "Low": {"bg": "rgba(22, 163, 74, 0.14)", "border": "#16A34A", "text": "#22C55E"},
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .cp-header {
            padding: 1.15rem 1.4rem;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.04) 0%, rgba(37, 99, 235, 0.07) 100%);
            margin-bottom: 1.25rem;
        }
        .cp-header-title {
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0 0 0.25rem 0;
        }
        .cp-header-sub {
            font-size: 0.94rem;
            opacity: 0.82;
            margin: 0;
        }
        .cp-kpi-card {
            padding: 1rem 1.15rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.24);
            background: rgba(148, 163, 184, 0.05);
            height: 100%;
        }
        .cp-kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.72;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .cp-kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            line-height: 1.15;
            margin-bottom: 0.2rem;
        }
        .cp-kpi-note {
            font-size: 0.8rem;
            opacity: 0.72;
        }
        .cp-card {
            padding: 1.1rem 1.25rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.24);
            background: rgba(148, 163, 184, 0.04);
            margin-bottom: 0.85rem;
        }
        .cp-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            border: 1px solid transparent;
        }
        .cp-chip {
            display: inline-block;
            padding: 0.18rem 0.55rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
            border-radius: 6px;
            font-size: 0.8rem;
            border: 1px solid rgba(37, 99, 235, 0.35);
            background: rgba(37, 99, 235, 0.09);
        }
        .cp-section-title {
            font-size: 1.12rem;
            font-weight: 650;
            margin: 0.5rem 0 0.75rem 0;
            letter-spacing: -0.01em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="cp-header">
            <div class="cp-header-title">{html.escape(title)}</div>
            <p class="cp-header-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f"""
        <div class="cp-kpi-card">
            <div class="cp-kpi-label">{html.escape(label)}</div>
            <div class="cp-kpi-value">{html.escape(value)}</div>
            <div class="cp-kpi-note">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_severity_badge(severity: str) -> str:
    style = SEVERITY_COLORS.get(
        severity,
        {"bg": "rgba(100,116,139,0.14)", "border": "#64748B", "text": "#94A3B8"},
    )
    return (
        f'<span class="cp-badge" style="background:{style["bg"]};'
        f'border-color:{style["border"]};color:{style["text"]};">'
        f"{html.escape(severity)}</span>"
    )
