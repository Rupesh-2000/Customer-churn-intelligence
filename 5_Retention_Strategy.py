"""Page 5: Revenue at Risk & Actionable Retention Strategy."""

from __future__ import annotations

import html

import plotly.express as px
import streamlit as st

from src.business_insights import (
    compute_revenue_at_risk_metrics,
    generate_segment_recommendations,
)
from utils.dashboard_ui import (
    inject_custom_css,
    render_info_banner,
    render_kpi_row,
    render_page_header,
    render_risk_threshold_sidebar,
    safe_load_portfolio,
    style_plotly_chart,
)
from utils.helpers import format_currency

st.set_page_config(page_title="Retention Strategy | Churn Intelligence", page_icon="🛡️", layout="wide")
inject_custom_css()
low_thresh, high_thresh = render_risk_threshold_sidebar()

df = safe_load_portfolio(low_thresh, high_thresh)
if df is None or df.empty:
    render_page_header(
        title="Revenue at Risk & Retention Strategy",
        subtitle="Quantify probabilistic revenue exposure and prioritize data-backed customer retention campaigns.",
        eyebrow="Retention Playbook",
    )
    st.stop()

rev_metrics = compute_revenue_at_risk_metrics(df)

render_page_header(
    title="Revenue at Risk & Retention Strategy",
    subtitle="Quantify probabilistic MRR exposure and deploy targeted interventions across high-impact customer segments.",
    eyebrow="Retention Playbook",
    status_text=f"Exposure: {rev_metrics['revenue_at_risk_pct']:.1f}% of MRR",
    status_tone="amber",
)

render_kpi_row(
    [
        {
            "label": "Total Monthly Revenue",
            "value": format_currency(rev_metrics["total_monthly_revenue"]),
            "sublabel": "Active portfolio MRR",
            "accent": "blue",
            "icon": "💵",
        },
        {
            "label": "Est. Monthly Rev. at Risk",
            "value": format_currency(rev_metrics["total_estimated_revenue_at_risk"]),
            "sublabel": "Sum(MonthlyCharges × Prob.)",
            "accent": "rose",
            "icon": "⚠️",
        },
        {
            "label": "Portfolio Exposure",
            "value": f"{rev_metrics['revenue_at_risk_pct']:.2f}%",
            "sublabel": "Share of monthly recurring revenue",
            "accent": "amber",
            "icon": "📊",
        },
        {
            "label": "Annualized Est. Exposure",
            "value": format_currency(rev_metrics["total_estimated_revenue_at_risk"] * 12),
            "sublabel": "12-month run-rate exposure",
            "accent": "violet",
            "icon": "📅",
        },
    ]
)

render_info_banner(
    "Methodology Disclaimer",
    "Estimated Monthly Revenue at Risk (<code>Monthly Charges × Churn Probability</code>) is a <strong>probabilistic estimate</strong> "
    "of monthly recurring revenue exposure, <strong>not</strong> confirmed lost revenue.",
    tone="warn",
)

# Revenue Breakdown Charts
col_a, col_b = st.columns(2)
with col_a:
    with st.container(border=True):
        by_contract = rev_metrics["by_contract"]
        fig_rev_contract = px.bar(
            by_contract,
            x="Contract",
            y="EstimatedRevenueAtRisk",
            text="EstimatedRevenueAtRisk",
            color="AvgChurnProbPct",
            color_continuous_scale=["#3B82F6", "#F59E0B", "#EF4444"],
            title="Estimated Monthly Revenue at Risk by Contract Type",
            labels={"EstimatedRevenueAtRisk": "Est. Revenue at Risk ($/mo)", "AvgChurnProbPct": "Avg Risk %"},
        )
        fig_rev_contract.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
        style_plotly_chart(fig_rev_contract, height=370)
        fig_rev_contract.update_layout(coloraxis_showscale=False)
        fig_rev_contract.update_yaxes(range=[0, max(by_contract["EstimatedRevenueAtRisk"].max() * 1.2, 100)])
        st.plotly_chart(fig_rev_contract, use_container_width=True)

with col_b:
    with st.container(border=True):
        by_risk = rev_metrics["by_risk_category"]
        fig_rev_risk = px.bar(
            by_risk,
            x="risk_category",
            y="EstimatedRevenueAtRisk",
            text="EstimatedRevenueAtRisk",
            color="risk_category",
            color_discrete_map={
                "Low Risk": "#10B981",
                "Medium Risk": "#F59E0B",
                "High Risk": "#EF4444",
            },
            title="Estimated Monthly Revenue at Risk by Risk Tier",
            labels={"EstimatedRevenueAtRisk": "Est. Revenue at Risk ($/mo)", "risk_category": "Risk Category"},
        )
        fig_rev_risk.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
        style_plotly_chart(fig_rev_risk, height=370, showlegend=False)
        fig_rev_risk.update_yaxes(range=[0, max(by_risk["EstimatedRevenueAtRisk"].max() * 1.2, 100)])
        st.plotly_chart(fig_rev_risk, use_container_width=True)

# Data-Driven Retention Recommendations
st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
st.markdown(
    '<div class="section-head">'
    '<span class="section-title">Data-Driven Retention Playbook</span>'
    '<span class="section-caption">Targeted interventions ranked by revenue exposure & risk concentration</span>'
    "</div>",
    unsafe_allow_html=True,
)
recommendations = generate_segment_recommendations(df)

if not recommendations:
    st.info("No elevated-risk segments detected under the current thresholds.")
else:
    badge_map = {
        "Critical": ("risk-badge-high", "CRITICAL"),
        "High": ("risk-badge-medium", "HIGH"),
        "Medium": ("risk-badge-low", "MEDIUM"),
    }
    for rec in recommendations:
        badge_cls, badge_txt = badge_map.get(rec["Priority"], ("risk-badge-low", rec["Priority"].upper()))
        with st.container(border=True):
            h1, h2, h3, h4 = st.columns([2.6, 1, 1, 1.2])
            with h1:
                st.markdown(
                    f'<span class="{badge_cls}">{html.escape(badge_txt)} PRIORITY</span>'
                    f'<div style="font-size:1.12rem;font-weight:700;color:#0F172A;margin-top:6px;">'
                    f"{html.escape(str(rec['Segment']))}</div>",
                    unsafe_allow_html=True,
                )
            h2.metric("Target Accounts", f"{rec['CustomerCount']:,}")
            h3.metric("Avg Churn Prob.", f"{rec['AvgChurnProbability']:.1f}%")
            h4.metric("Est. Rev. at Risk", format_currency(rec["EstimatedRevenueAtRisk"]))
            st.markdown(f"**Observed Signal:** {rec['DataSignal']}")
            st.markdown(f"**Recommended Action:** {rec['RecommendedAction']}")

# Top Customers by Revenue Exposure
st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
with st.container(border=True):
    top_left, top_right = st.columns([3, 1])
    top_left.markdown("**Top 20 Accounts by Estimated Monthly Revenue at Risk**")
    top_df = rev_metrics["top_customers"]
    with top_right:
        st.download_button(
            "Download High-Value List (CSV)",
            data=top_df.to_csv(index=False).encode("utf-8"),
            file_name="top_revenue_at_risk_customers.csv",
            mime="text/csv",
            use_container_width=True,
        )

    top_display = top_df.copy()
    if "churn_probability" in top_display.columns:
        top_display["churn_probability_pct"] = (top_display["churn_probability"] * 100.0).round(1)
        top_cols = [c if c != "churn_probability" else "churn_probability_pct" for c in top_df.columns]
    else:
        top_cols = list(top_df.columns)

    st.dataframe(
        top_display[top_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "customerID": st.column_config.TextColumn("Customer ID"),
            "Contract": st.column_config.TextColumn("Contract"),
            "tenure": st.column_config.NumberColumn("Tenure (mo)", format="%d"),
            "InternetService": st.column_config.TextColumn("Internet"),
            "MonthlyCharges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
            "churn_probability_pct": st.column_config.ProgressColumn(
                "Churn Risk (%)", format="%.1f%%", min_value=0.0, max_value=100.0
            ),
            "risk_category": st.column_config.TextColumn("Risk Tier"),
            "estimated_revenue_at_risk": st.column_config.NumberColumn("Est. Rev. Risk ($/mo)", format="$%.2f"),
        },
    )
