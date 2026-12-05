"""Page 1: Executive Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from database.db import DatabaseError, get_churn_by_contract
from src.eda import plot_churn_rate_by_dimension
from utils.dashboard_ui import (
    inject_custom_css,
    render_info_banner,
    render_kpi_row,
    render_page_header,
    render_risk_threshold_sidebar,
    safe_load_portfolio,
    style_plotly_chart,
)
from utils.helpers import format_currency, format_percentage

st.set_page_config(page_title="Executive Overview | Churn Intelligence", page_icon="📊", layout="wide")
inject_custom_css()
low_thresh, high_thresh = render_risk_threshold_sidebar()

df = safe_load_portfolio(low_thresh, high_thresh)
if df is None or df.empty:
    render_page_header(
        title="Executive Overview",
        subtitle="High-level portfolio health, churn patterns, and estimated monthly revenue exposure.",
        eyebrow="Portfolio Health",
    )
    st.stop()

total_customers = len(df)
has_actual_churn = "Churn" in df.columns and df["Churn"].notna().any()
churned_customers = int(df["Churn"].sum()) if has_actual_churn else 0
churn_rate = float(df["Churn"].mean()) if has_actual_churn else 0.0
avg_monthly_charges = float(df["MonthlyCharges"].mean())
total_mrr = float(df["MonthlyCharges"].sum())
high_risk_count = int((df["risk_category"] == "High Risk").sum())
est_rev_at_risk = float(df["estimated_revenue_at_risk"].sum())

render_page_header(
    title="Executive Overview",
    subtitle="High-level subscriber portfolio health, historical churn dynamics, and probabilistic monthly revenue exposure.",
    eyebrow="Portfolio Health",
    status_text=f"{total_customers:,} Active Subscribers",
    status_tone="blue",
)

render_kpi_row(
    [
        {
            "label": "Total Customers",
            "value": f"{total_customers:,}",
            "sublabel": f"Total MRR: {format_currency(total_mrr)}",
            "accent": "blue",
            "icon": "👥",
        },
        {
            "label": "Churned (Historical)",
            "value": f"{churned_customers:,}" if has_actual_churn else "N/A",
            "sublabel": f"{total_customers - churned_customers:,} retained" if has_actual_churn else "No target column",
            "accent": "slate",
            "icon": "📉",
        },
        {
            "label": "Historical Churn Rate",
            "value": format_percentage(churn_rate) if has_actual_churn else "N/A",
            "sublabel": "Baseline portfolio attrition",
            "accent": "amber",
            "icon": "📊",
        },
        {
            "label": "Avg Monthly Charges",
            "value": format_currency(avg_monthly_charges),
            "sublabel": f"Median tenure: {df['tenure'].median():.0f} mo",
            "accent": "violet",
            "icon": "💳",
        },
        {
            "label": "High-Risk Customers",
            "value": f"{high_risk_count:,}",
            "sublabel": f"Prob. ≥ {int(high_thresh * 100)}% ({high_risk_count / total_customers * 100:.1f}%)",
            "accent": "rose",
            "icon": "🚨",
        },
        {
            "label": "Est. Rev. at Risk / Mo",
            "value": format_currency(est_rev_at_risk),
            "sublabel": f"{(est_rev_at_risk / total_mrr * 100) if total_mrr else 0:.1f}% of monthly revenue",
            "accent": "amber",
            "icon": "⚠️",
        },
    ]
)

render_info_banner(
    "Methodology Note",
    "Estimated Monthly Revenue at Risk is calculated as <code>Monthly Charges × Predicted Churn Probability</code>. "
    "It represents probabilistic monthly exposure, not confirmed lost revenue.",
    tone="info",
)

# Row 1: Risk Distribution & Churn by Contract
col_left, col_right = st.columns(2)

with col_left:
    with st.container(border=True):
        risk_counts = (
            df["risk_category"]
            .value_counts()
            .reindex(["Low Risk", "Medium Risk", "High Risk"], fill_value=0)
            .reset_index()
        )
        risk_counts.columns = ["Risk Category", "Customers"]
        fig_risk = px.pie(
            risk_counts,
            names="Risk Category",
            values="Customers",
            hole=0.60,
            color="Risk Category",
            color_discrete_map={
                "Low Risk": "#10B981",
                "Medium Risk": "#F59E0B",
                "High Risk": "#EF4444",
            },
            title="Predicted Customer Risk Distribution",
        )
        fig_risk.update_traces(
            textposition="outside",
            textinfo="percent+label",
            marker=dict(line=dict(color="#FFFFFF", width=2)),
        )
        style_plotly_chart(fig_risk, height=380)
        fig_risk.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
            annotations=[
                dict(
                    text=f"<b>{total_customers:,}</b><br><span style='font-size:11px;color:#64748B'>Subscribers</span>",
                    x=0.5,
                    y=0.5,
                    font_size=18,
                    showarrow=False,
                )
            ],
        )
        st.plotly_chart(fig_risk, use_container_width=True)

with col_right:
    with st.container(border=True):
        if has_actual_churn:
            fig_contract = plot_churn_rate_by_dimension(df, "Contract", "Historical Churn Rate by Contract Type")
            style_plotly_chart(fig_contract, height=380)
            fig_contract.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_contract, use_container_width=True)
        else:
            contract_risk = (
                df.groupby("Contract", dropna=False)["churn_probability"]
                .mean()
                .mul(100)
                .reset_index(name="AvgChurnProbPct")
            )
            fig_contract = px.bar(
                contract_risk,
                x="Contract",
                y="AvgChurnProbPct",
                text="AvgChurnProbPct",
                color="AvgChurnProbPct",
                color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
                title="Average Predicted Churn Probability by Contract",
                labels={"AvgChurnProbPct": "Avg Churn Risk (%)"},
            )
            fig_contract.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            style_plotly_chart(fig_contract, height=380)
            fig_contract.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_contract, use_container_width=True)

# Row 2: Churn by Tenure & Customer Segmentation
col_left2, col_right2 = st.columns(2)

with col_left2:
    with st.container(border=True):
        work_tenure = df.copy()
        work_tenure["TenureBucket"] = pd.cut(
            pd.to_numeric(work_tenure["tenure"], errors="coerce").fillna(0),
            bins=[-0.01, 12, 24, 48, 100],
            labels=["0-12m", "13-24m", "25-48m", "49m+"],
        ).astype(str)
        order = ["0-12m", "13-24m", "25-48m", "49m+"]
        if has_actual_churn:
            tenure_agg = (
                work_tenure.groupby("TenureBucket", observed=False)
                .agg(
                    Customers=("customerID", "count"),
                    ActualChurnPct=("Churn", lambda s: round(float(s.mean()) * 100, 2)),
                    PredictedRiskPct=("churn_probability", lambda s: round(float(s.mean()) * 100, 2)),
                )
                .reset_index()
            )
            tenure_agg["TenureBucket"] = pd.Categorical(tenure_agg["TenureBucket"], categories=order, ordered=True)
            tenure_agg = tenure_agg.sort_values("TenureBucket")
            fig_tenure = px.line(
                tenure_agg,
                x="TenureBucket",
                y=["ActualChurnPct", "PredictedRiskPct"],
                markers=True,
                title="Actual Churn vs. Predicted Risk by Tenure Band",
                labels={"value": "Rate (%)", "TenureBucket": "Tenure Band", "variable": "Metric"},
                color_discrete_map={
                    "ActualChurnPct": "#EF4444",
                    "PredictedRiskPct": "#2563EB",
                },
            )
            fig_tenure.update_traces(line=dict(width=3), marker=dict(size=9))
        else:
            tenure_agg = (
                work_tenure.groupby("TenureBucket", observed=False)
                .agg(PredictedRiskPct=("churn_probability", lambda s: round(float(s.mean()) * 100, 2)))
                .reset_index()
            )
            tenure_agg["TenureBucket"] = pd.Categorical(tenure_agg["TenureBucket"], categories=order, ordered=True)
            tenure_agg = tenure_agg.sort_values("TenureBucket")
            fig_tenure = px.line(
                tenure_agg,
                x="TenureBucket",
                y="PredictedRiskPct",
                markers=True,
                title="Predicted Churn Risk by Tenure Band",
                labels={"PredictedRiskPct": "Predicted Risk (%)", "TenureBucket": "Tenure Band"},
            )
            fig_tenure.update_traces(line=dict(width=3, color="#2563EB"), marker=dict(size=9))

        style_plotly_chart(fig_tenure, height=380)
        fig_tenure.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text=""))
        st.plotly_chart(fig_tenure, use_container_width=True)

with col_right2:
    with st.container(border=True):
        seg_df = (
            df.groupby(["Contract", "InternetService", "risk_category"], dropna=False)
            .agg(
                Customers=("customerID", "count"),
                EstRevenueAtRisk=("estimated_revenue_at_risk", "sum"),
            )
            .reset_index()
        )
        fig_seg = px.treemap(
            seg_df,
            path=["Contract", "InternetService", "risk_category"],
            values="Customers",
            color="EstRevenueAtRisk",
            color_continuous_scale="YlOrRd",
            title="Customer Segmentation (Contract → Internet → Risk Tier)",
        )
        fig_seg.update_traces(
            hovertemplate="<b>%{label}</b><br>Customers: %{value:,}<br>Est. Rev at Risk: $%{color:,.2f}<extra></extra>"
        )
        style_plotly_chart(fig_seg, height=380)
        fig_seg.update_layout(margin=dict(t=52, b=12, l=12, r=12))
        st.plotly_chart(fig_seg, use_container_width=True)

# SQL Summary Table
st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
with st.container(border=True):
    st.markdown(
        '<div class="section-head">'
        '<span class="section-title">SQL Warehouse Contract Performance Summary</span>'
        '<span class="section-caption">Queried directly from normalized SQLite tables</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    try:
        sql_contract_df = get_churn_by_contract()
        if not sql_contract_df.empty:
            st.dataframe(
                sql_contract_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Contract": st.column_config.TextColumn("Contract Type"),
                    "TotalCustomers": st.column_config.NumberColumn("Total Customers", format="%d"),
                    "ChurnedCustomers": st.column_config.NumberColumn("Churned Customers", format="%d"),
                    "ChurnRatePct": st.column_config.ProgressColumn(
                        "Historical Churn Rate (%)",
                        format="%.2f%%",
                        min_value=0.0,
                        max_value=100.0,
                    ),
                    "AvgMonthlyCharges": st.column_config.NumberColumn("Avg Monthly Charge", format="$%.2f"),
                    "EstimatedRevenueAtRisk": st.column_config.NumberColumn("Est. Monthly Rev. at Risk", format="$%,.2f"),
                },
            )
    except DatabaseError as exc:
        st.warning(f"SQLite summary unavailable: {exc}")
