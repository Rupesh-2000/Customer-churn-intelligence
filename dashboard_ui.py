"""Shared Streamlit UI helpers for executive styling, theme components, sidebar controls, and data loading."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from database.db import DatabaseError, get_joined_customer_view
from src.data_cleaning import clean_telco_data
from src.data_loader import DatasetLoadError, load_raw_data
from src.predict import ModelNotFoundError, PredictionError, load_trained_model, predict_churn
from utils.helpers import categorize_risk_series, estimate_revenue_at_risk, load_json

PALETTE = {
    "primary": "#2563EB",
    "primary_dark": "#1D4ED8",
    "indigo": "#4F46E5",
    "violet": "#7C3AED",
    "emerald": "#10B981",
    "emerald_dark": "#059669",
    "amber": "#F59E0B",
    "amber_dark": "#D97706",
    "rose": "#EF4444",
    "rose_dark": "#DC2626",
    "slate_900": "#0F172A",
    "slate_700": "#334155",
    "slate_500": "#64748B",
    "slate_300": "#CBD5E1",
    "slate_200": "#E2E8F0",
    "slate_100": "#F1F5F9",
    "slate_50": "#F8FAFC",
    "white": "#FFFFFF",
}

ACCENT_COLORS = {
    "blue": ("#2563EB", "#EFF6FF", "#1E40AF"),
    "emerald": ("#10B981", "#ECFDF5", "#065F46"),
    "amber": ("#F59E0B", "#FFFBEB", "#92400E"),
    "rose": ("#EF4444", "#FEF2F2", "#991B1B"),
    "violet": ("#7C3AED", "#F5F3FF", "#5B21B6"),
    "slate": ("#475569", "#F1F5F9", "#334155"),
}


def inject_custom_css() -> None:
    """Apply cohesive executive BI typography, cards, sidebar polish, and table styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            font-variant-numeric: tabular-nums;
        }

        .stApp {
            background-color: #F4F7FB;
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }

        /* Sidebar polish */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {
            border-radius: 10px;
            margin: 2px 8px;
            padding: 6px 12px;
            transition: background-color 0.15s ease, color 0.15s ease;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {
            background-color: #F1F5F9;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"][aria-current="page"] {
            background: linear-gradient(90deg, #EFF6FF 0%, #F8FAFC 100%);
            border-left: 3px solid #2563EB;
            font-weight: 600;
        }

        .sidebar-brand {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            color: #FFFFFF;
            padding: 14px 16px;
            border-radius: 12px;
            margin-bottom: 14px;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12);
        }
        .sidebar-brand-eyebrow {
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #93C5FD;
            font-weight: 700;
            margin-bottom: 2px;
        }
        .sidebar-brand-title {
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: -0.01em;
            color: #FFFFFF;
        }

        /* Hero page header */
        .hero-header {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #1E3A8A 100%);
            border-radius: 16px;
            padding: 22px 26px;
            margin-bottom: 18px;
            color: #FFFFFF;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 14px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.10);
        }
        .hero-eyebrow {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.10em;
            font-weight: 700;
            color: #93C5FD;
            margin-bottom: 4px;
        }
        .hero-title {
            font-size: 1.7rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin: 0;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 0.92rem;
            color: #CBD5E1;
            margin-top: 6px;
            line-height: 1.45;
            max-width: 780px;
        }
        .hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 7px 14px;
            border-radius: 999px;
            font-size: 0.80rem;
            font-weight: 600;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.22);
            color: #F8FAFC;
            backdrop-filter: blur(6px);
            white-space: nowrap;
        }
        .hero-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }

        /* Custom KPI cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 15px 17px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
            height: 100%;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.07);
        }
        .kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 6px;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-icon {
            width: 26px;
            height: 26px;
            border-radius: 8px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 0.85rem;
            font-weight: 700;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 800;
            color: #0F172A;
            letter-spacing: -0.02em;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 5px;
            line-height: 1.3;
        }

        /* Native stMetric fallback styling */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        /* Bordered Streamlit containers -> elevated white cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 14px !important;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }

        /* Section heading */
        .section-head {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            margin: 10px 0 8px 0;
        }
        .section-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.01em;
        }
        .section-caption {
            font-size: 0.82rem;
            color: #64748B;
        }

        /* Styled callout banner */
        .callout-banner {
            border-radius: 12px;
            padding: 12px 16px;
            margin: 10px 0 14px 0;
            border: 1px solid #E2E8F0;
            border-left-width: 4px;
            font-size: 0.87rem;
            line-height: 1.45;
        }
        .callout-info {
            background: #EFF6FF;
            border-color: #BFDBFE;
            border-left-color: #2563EB;
            color: #1E3A8A;
        }
        .callout-warn {
            background: #FFFBEB;
            border-color: #FDE68A;
            border-left-color: #D97706;
            color: #78350F;
        }
        .callout-success {
            background: #ECFDF5;
            border-color: #A7F3D0;
            border-left-color: #059669;
            color: #064E3B;
        }

        /* Risk Badges */
        .risk-badge-high {
            background-color: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FECACA;
            padding: 3px 10px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.76rem;
            display: inline-block;
        }
        .risk-badge-medium {
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
            padding: 3px 10px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.76rem;
            display: inline-block;
        }
        .risk-badge-low {
            background-color: #D1FAE5;
            color: #065F46;
            border: 1px solid #A7F3D0;
            padding: 3px 10px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.76rem;
            display: inline-block;
        }

        /* Profile attribute grid */
        .profile-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 8px;
            margin: 6px 0 14px 0;
        }
        .profile-chip {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 8px 11px;
        }
        .profile-chip-label {
            font-size: 0.70rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            font-weight: 600;
        }
        .profile-chip-value {
            font-size: 0.88rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 2px;
        }

        /* Action checklist items */
        .action-item {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 3px solid #2563EB;
            border-radius: 9px;
            padding: 9px 12px;
            margin-bottom: 7px;
            font-size: 0.86rem;
            color: #1E293B;
            line-height: 1.4;
        }

        /* Tabs styling */
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            border-radius: 8px 8px 0 0;
        }

        /* Threshold pills in sidebar */
        .thresh-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    eyebrow: str = "Telco Retention Intelligence",
    status_text: str | None = None,
    status_tone: str = "emerald",
) -> None:
    """Render a consistent executive dark-gradient hero header at the top of a page."""
    dot_color = ACCENT_COLORS.get(status_tone, ACCENT_COLORS["emerald"])[0]
    pill_html = ""
    if status_text:
        pill_html = (
            f'<div class="hero-pill">'
            f'<span class="hero-dot" style="background:{dot_color};"></span>'
            f"{html.escape(status_text)}"
            f"</div>"
        )

    st.markdown(
        f"""
        <div class="hero-header">
            <div>
                <div class="hero-eyebrow">{html.escape(eyebrow)}</div>
                <h1 class="hero-title">{html.escape(title)}</h1>
                <div class="hero-subtitle">{html.escape(subtitle)}</div>
            </div>
            {pill_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: list[dict[str, Any]]) -> None:
    """Render a responsive row of styled KPI cards with colored accents."""
    if not cards:
        return
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        accent_key = card.get("accent", "blue")
        border_col, bg_col, text_col = ACCENT_COLORS.get(accent_key, ACCENT_COLORS["blue"])
        label = html.escape(str(card.get("label", "")))
        value = html.escape(str(card.get("value", "")))
        sublabel = card.get("sublabel")
        icon = card.get("icon", "")
        icon_html = (
            f'<span class="kpi-icon" style="background:{bg_col};color:{text_col};">{html.escape(str(icon))}</span>'
            if icon
            else ""
        )
        sub_html = f'<div class="kpi-sub">{html.escape(str(sublabel))}</div>' if sublabel else ""
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top: 3px solid {border_col};">
                    <div class="kpi-top">
                        <span class="kpi-label">{label}</span>
                        {icon_html}
                    </div>
                    <div class="kpi-value">{value}</div>
                    {sub_html}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_info_banner(title: str, body: str, tone: str = "info") -> None:
    """Render a sleek bordered callout banner (info | warn | success)."""
    cls = {
        "info": "callout-info",
        "warn": "callout-warn",
        "success": "callout-success",
    }.get(tone, "callout-info")
    st.markdown(
        f'<div class="callout-banner {cls}"><strong>{html.escape(title)}:</strong> {body}</div>',
        unsafe_allow_html=True,
    )


def risk_badge_html(risk_category: str) -> str:
    """Return a styled pill badge for Low / Medium / High Risk."""
    cls = {
        "High Risk": "risk-badge-high",
        "Medium Risk": "risk-badge-medium",
        "Low Risk": "risk-badge-low",
    }.get(risk_category, "risk-badge-low")
    return f'<span class="{cls}">{html.escape(str(risk_category))}</span>'


def render_profile_grid(items: list[tuple[str, Any]]) -> None:
    """Render structured 2-column attribute chips for customer inspection."""
    chips = []
    for label, val in items:
        chips.append(
            f'<div class="profile-chip">'
            f'<div class="profile-chip-label">{html.escape(str(label))}</div>'
            f'<div class="profile-chip-value">{html.escape(str(val))}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="profile-grid">{"".join(chips)}</div>', unsafe_allow_html=True)


def style_plotly_chart(
    fig: go.Figure,
    height: int = 380,
    showlegend: bool | None = None,
) -> go.Figure:
    """Apply consistent executive BI visual styling to any Plotly figure."""
    layout_kwargs: dict[str, Any] = dict(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            color="#334155",
            size=12,
        ),
        title=dict(
            font=dict(size=15, color="#0F172A"),
            x=0.0,
            xanchor="left",
            pad=dict(b=10),
        ),
        margin=dict(t=52, b=36, l=36, r=20),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(color="#FFFFFF", size=12),
        ),
    )
    if showlegend is not None:
        layout_kwargs["showlegend"] = showlegend
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0", tickfont=dict(color="#475569"))
    fig.update_yaxes(
        gridcolor="#F1F5F9",
        gridwidth=1,
        zerolinecolor="#E2E8F0",
        tickfont=dict(color="#475569"),
    )
    return fig


def render_risk_threshold_sidebar() -> tuple[float, float]:
    """Render adjustable risk threshold sliders in the sidebar and persist in session_state."""
    if "low_threshold" not in st.session_state:
        st.session_state["low_threshold"] = config.DEFAULT_LOW_RISK_THRESHOLD
    if "high_threshold" not in st.session_state:
        st.session_state["high_threshold"] = config.DEFAULT_HIGH_RISK_THRESHOLD

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-eyebrow">Analytics Suite</div>
                <div class="sidebar-brand-title">Telco Churn Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Risk Threshold Controls")
        low_pct = st.slider(
            "Low / Medium Risk Cutoff (%)",
            min_value=10,
            max_value=50,
            value=int(round(st.session_state["low_threshold"] * 100)),
            step=5,
            help="Customers below this churn probability are classified as Low Risk.",
        )
        high_min = max(low_pct + 5, 35)
        default_high = max(int(round(st.session_state["high_threshold"] * 100)), high_min)
        high_pct = st.slider(
            "Medium / High Risk Cutoff (%)",
            min_value=high_min,
            max_value=90,
            value=min(default_high, 90),
            step=5,
            help="Customers at or above this churn probability are classified as High Risk.",
        )

        st.session_state["low_threshold"] = low_pct / 100.0
        st.session_state["high_threshold"] = high_pct / 100.0

        st.markdown(
            f"""
            <div class="thresh-pills">
                <span class="risk-badge-low">Low &lt; {low_pct}%</span>
                <span class="risk-badge-medium">Med {low_pct}–{high_pct - 1}%</span>
                <span class="risk-badge-high">High ≥ {high_pct}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()
        st.caption("Powered by SQLite • Scikit-learn • XGBoost • SHAP")

    return st.session_state["low_threshold"], st.session_state["high_threshold"]


def apply_thresholds(
    df: pd.DataFrame, low_threshold: float, high_threshold: float
) -> pd.DataFrame:
    """Recalculate risk_category and estimated_revenue_at_risk using current thresholds."""
    if df.empty or "churn_probability" not in df.columns:
        return df
    work = df.copy()
    work["risk_category"] = categorize_risk_series(
        work["churn_probability"], low_threshold=low_threshold, high_threshold=high_threshold
    )
    if "MonthlyCharges" in work.columns:
        work["estimated_revenue_at_risk"] = estimate_revenue_at_risk(
            work["MonthlyCharges"], work["churn_probability"]
        )
    return work


@st.cache_resource(show_spinner=False)
def get_cached_model():
    """Load and cache the trained Joblib pipeline."""
    return load_trained_model()


@st.cache_data(show_spinner=False)
def load_portfolio_data() -> pd.DataFrame:
    """Load customer portfolio and predictions from SQLite, falling back to processed/raw CSV."""
    try:
        if config.DATABASE_PATH.exists():
            db_df = get_joined_customer_view()
            if not db_df.empty and db_df["churn_probability"].notna().all():
                return db_df
    except DatabaseError:
        pass

    if config.PROCESSED_DATA_PATH.exists():
        df = pd.read_csv(config.PROCESSED_DATA_PATH)
    else:
        raw_df, _ = load_raw_data(require_target=False, auto_download=False)
        df, _ = clean_telco_data(raw_df, include_target=False)

    model = get_cached_model()
    return predict_churn(df, model=model)


def safe_load_portfolio(low_threshold: float, high_threshold: float) -> pd.DataFrame | None:
    """Load portfolio data with user-friendly Streamlit error alerts on missing artifacts."""
    try:
        df = load_portfolio_data()
        return apply_thresholds(df, low_threshold, high_threshold)
    except DatasetLoadError as exc:
        st.error(f"Dataset Error: {exc}")
        st.info(
            "Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` inside `data/raw/` "
            "or run `python -m src.train` from the project root."
        )
    except ModelNotFoundError as exc:
        st.error(f"Model Not Found: {exc}")
        st.info("Run `python -m src.train` or click **Train / Initialize Pipeline** on the Home page.")
    except (PredictionError, DatabaseError, Exception) as exc:
        st.error(f"Application Data Error: {exc}")
    return None


def load_model_comparison_safe() -> dict | None:
    """Load saved model evaluation comparison JSON safely."""
    if not config.MODEL_COMPARISON_PATH.exists():
        return None
    try:
        return load_json(config.MODEL_COMPARISON_PATH)
    except Exception:
        return None


def load_model_metadata_safe() -> dict | None:
    """Load saved model metadata JSON safely."""
    if not config.MODEL_METADATA_PATH.exists():
        return None
    try:
        return load_json(config.MODEL_METADATA_PATH)
    except Exception:
        return None
