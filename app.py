"""Entry point for the Customer Churn Prediction & Retention Intelligence Streamlit application."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

import config
from database.db import get_executive_kpis
from src.train import run_training_pipeline
from utils.dashboard_ui import (
    inject_custom_css,
    load_model_metadata_safe,
    render_info_banner,
    render_kpi_row,
    render_page_header,
    render_risk_threshold_sidebar,
    safe_load_portfolio,
    style_plotly_chart,
)
from utils.helpers import format_currency, format_percentage

st.set_page_config(
    page_title="Telco Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
low_thresh, high_thresh = render_risk_threshold_sidebar()

raw_ready = config.DEFAULT_RAW_DATA_PATH.exists()
model_ready = config.MODEL_ARTIFACT_PATH.exists()
db_ready = config.DATABASE_PATH.exists()
meta = load_model_metadata_safe() or {}
best_model_name = meta.get("best_model_name", "Trained Pipeline")

all_ready = raw_ready and model_ready and db_ready
render_page_header(
    title="Customer Churn & Retention Intelligence",
    subtitle=(
        "Executive ML & Business Intelligence platform for predicting telecom subscriber churn, "
        "quantifying monthly revenue exposure, explaining SHAP risk drivers, and prioritizing retention actions."
    ),
    eyebrow="Command Center",
    status_text=f"Pipeline Ready • {best_model_name}" if all_ready else "Initialization Required",
    status_tone="emerald" if all_ready else "amber",
)

# System Readiness Strip
render_kpi_row(
    [
        {
            "label": "Raw Dataset",
            "value": "Ready" if raw_ready else "Missing",
            "sublabel": "IBM Telco Customer CSV",
            "accent": "emerald" if raw_ready else "rose",
            "icon": "📁",
        },
        {
            "label": "Active ML Model",
            "value": best_model_name if model_ready else "Missing",
            "sublabel": f"Seed {meta.get('random_state', 42)} • Stratified CV" if model_ready else "Train required",
            "accent": "blue" if model_ready else "rose",
            "icon": "🧠",
        },
        {
            "label": "SQLite Warehouse",
            "value": "Connected" if db_ready else "Offline",
            "sublabel": "Normalized 4-table schema",
            "accent": "violet" if db_ready else "amber",
            "icon": "🗄️",
        },
        {
            "label": "Risk Cutoffs",
            "value": f"{int(low_thresh * 100)}% / {int(high_thresh * 100)}%",
            "sublabel": "Adjustable via sidebar",
            "accent": "amber",
            "icon": "🎚️",
        },
    ]
)

if not all_ready:
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    render_info_banner(
        "Action Required",
        "Some pipeline artifacts are not initialized yet. Open **Pipeline Management & Initialization** below to load data, train models, and populate SQLite.",
        tone="warn",
    )

# Live Executive Snapshot
st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
portfolio_df = safe_load_portfolio(low_thresh, high_thresh) if (model_ready or db_ready) else None

if portfolio_df is not None and not portfolio_df.empty:
    total_cust = len(portfolio_df)
    has_churn = "Churn" in portfolio_df.columns and portfolio_df["Churn"].notna().any()
    churn_rate = float(portfolio_df["Churn"].mean()) if has_churn else 0.0
    avg_charge = float(portfolio_df["MonthlyCharges"].mean())
    high_risk_cnt = int((portfolio_df["risk_category"] == "High Risk").sum())
    rev_at_risk = float(portfolio_df["estimated_revenue_at_risk"].sum())
    total_mrr = float(portfolio_df["MonthlyCharges"].sum())

    st.markdown(
        '<div class="section-head">'
        '<span class="section-title">Live Portfolio Snapshot</span>'
        '<span class="section-caption">Updates dynamically with sidebar risk thresholds</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    render_kpi_row(
        [
            {
                "label": "Total Subscribers",
                "value": f"{total_cust:,}",
                "sublabel": f"Total MRR: {format_currency(total_mrr)}",
                "accent": "blue",
                "icon": "👥",
            },
            {
                "label": "Historical Churn",
                "value": format_percentage(churn_rate) if has_churn else "N/A",
                "sublabel": f"{int(portfolio_df['Churn'].sum()):,} churned accounts" if has_churn else "Inference dataset",
                "accent": "slate",
                "icon": "📉",
            },
            {
                "label": "Avg Monthly Charge",
                "value": format_currency(avg_charge),
                "sublabel": f"Avg tenure: {portfolio_df['tenure'].mean():.1f} mo",
                "accent": "violet",
                "icon": "💳",
            },
            {
                "label": "High-Risk Accounts",
                "value": f"{high_risk_cnt:,}",
                "sublabel": f"{(high_risk_cnt / total_cust * 100):.1f}% of portfolio (≥{int(high_thresh * 100)}%)",
                "accent": "rose",
                "icon": "🚨",
            },
            {
                "label": "Est. Rev. at Risk / Mo",
                "value": format_currency(rev_at_risk),
                "sublabel": f"{(rev_at_risk / total_mrr * 100) if total_mrr else 0:.1f}% of monthly revenue",
                "accent": "amber",
                "icon": "⚠️",
            },
        ]
    )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
    snap_left, snap_right = st.columns(2)
    with snap_left:
        with st.container(border=True):
            risk_summary = (
                portfolio_df.groupby("risk_category", observed=False)
                .agg(Customers=("customerID", "count"), EstRevAtRisk=("estimated_revenue_at_risk", "sum"))
                .reindex(["Low Risk", "Medium Risk", "High Risk"])
                .fillna(0)
                .reset_index()
            )
            fig_tier = px.bar(
                risk_summary,
                x="Customers",
                y="risk_category",
                orientation="h",
                text="Customers",
                color="risk_category",
                color_discrete_map={
                    "Low Risk": "#10B981",
                    "Medium Risk": "#F59E0B",
                    "High Risk": "#EF4444",
                },
                hover_data={"EstRevAtRisk": ":$,.2f"},
                title="Active Portfolio by Risk Tier",
                labels={"risk_category": "", "Customers": "Subscribers"},
            )
            fig_tier.update_traces(texttemplate="%{text:,}", textposition="outside")
            style_plotly_chart(fig_tier, height=290, showlegend=False)
            fig_tier.update_xaxes(range=[0, max(risk_summary["Customers"].max() * 1.18, 10)])
            st.plotly_chart(fig_tier, use_container_width=True)

    with snap_right:
        with st.container(border=True):
            contract_summary = (
                portfolio_df.groupby("Contract", dropna=False)
                .agg(
                    AvgProbPct=("churn_probability", lambda s: round(float(s.mean()) * 100, 1)),
                    EstRevAtRisk=("estimated_revenue_at_risk", "sum"),
                )
                .reset_index()
                .sort_values("EstRevAtRisk", ascending=False)
            )
            fig_c = px.bar(
                contract_summary,
                x="Contract",
                y="EstRevAtRisk",
                text="EstRevAtRisk",
                color="AvgProbPct",
                color_continuous_scale=["#3B82F6", "#F59E0B", "#EF4444"],
                title="Estimated Monthly Revenue at Risk by Contract",
                labels={"EstRevAtRisk": "Rev. at Risk ($/mo)", "AvgProbPct": "Avg Risk %"},
            )
            fig_c.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
            style_plotly_chart(fig_c, height=290)
            fig_c.update_layout(coloraxis_showscale=False)
            fig_c.update_yaxes(range=[0, max(contract_summary["EstRevAtRisk"].max() * 1.2, 100)])
            st.plotly_chart(fig_c, use_container_width=True)

elif db_ready:
    try:
        kpis = get_executive_kpis()
        render_kpi_row(
            [
                {"label": "Total Customers", "value": f"{int(kpis.get('total_customers', 0)):,}", "accent": "blue", "icon": "👥"},
                {"label": "Churned (Historical)", "value": f"{int(kpis.get('churned_customers', 0)):,}", "accent": "slate", "icon": "📉"},
                {"label": "Historical Churn Rate", "value": format_percentage(float(kpis.get("churn_rate", 0.0))), "accent": "amber", "icon": "📊"},
                {"label": "Avg Monthly Charge", "value": format_currency(float(kpis.get("avg_monthly_charges", 0.0))), "accent": "violet", "icon": "💳"},
                {"label": "Est. Rev. at Risk / Mo", "value": format_currency(float(kpis.get("estimated_revenue_at_risk", 0.0))), "accent": "rose", "icon": "⚠️"},
            ]
        )
    except Exception as exc:
        st.warning(f"Could not read database KPIs: {exc}")

# Workspace Navigation Cards
st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
st.markdown(
    '<div class="section-head">'
    '<span class="section-title">Intelligence Workspaces</span>'
    '<span class="section-caption">Jump directly to any analytical module</span>'
    "</div>",
    unsafe_allow_html=True,
)

nav_items = [
    ("pages/1_Executive_Overview.py", "📊 Executive Overview", "Portfolio KPIs, risk distribution, tenure cohorts, and SQL summaries."),
    ("pages/2_Churn_Analysis.py", "🔍 Churn Analysis", "Multi-filter EDA across contracts, services, billing, and Cramér's V."),
    ("pages/3_Customer_Risk.py", "🎯 Customer Risk & SHAP", "Account-level probabilities, SHAP local drivers, and batch CSV scoring."),
    ("pages/4_Model_Performance.py", "📈 Model Performance", "ROC curves, confusion matrices, model benchmarks, and global SHAP."),
    ("pages/5_Retention_Strategy.py", "🛡️ Retention Strategy", "Probabilistic revenue exposure and prioritized retention playbooks."),
]

nav_cols = st.columns(5)
for col, (page_path, title, desc) in zip(nav_cols, nav_items):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(desc)
            st.page_link(page_path, label="Open module →", use_container_width=True)

# Pipeline Management
st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
with st.expander("Pipeline Management & Retraining", expanded=not all_ready):
    st.markdown(
        f"- **Dataset Path**: `{config.DEFAULT_RAW_DATA_PATH}`\n"
        f"- **Model Artifact**: `{config.MODEL_ARTIFACT_PATH}`\n"
        f"- **SQLite Database**: `{config.DATABASE_PATH}`"
    )
    if st.button("Run / Retrain Full ML & Database Pipeline", type="primary"):
        with st.spinner("Running data cleaning, EDA, model training, evaluation, and SQLite ingestion..."):
            try:
                result = run_training_pipeline(auto_download=True, populate_db=True)
                st.cache_data.clear()
                st.cache_resource.clear()
                st.success(
                    f"Pipeline completed! Selected model: **{result['best_model_name']}** "
                    f"(Total Customers: {result['eda_overall']['total_customers']:,})."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Pipeline execution failed: {exc}")
