"""Page 2: Interactive Exploratory Churn Analysis."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.eda import (
    compute_association_analysis,
    plot_churn_rate_by_dimension,
    plot_correlation_heatmap,
    plot_monthly_charges_distribution,
    plot_tenure_distribution,
)
from utils.dashboard_ui import (
    inject_custom_css,
    render_kpi_row,
    render_page_header,
    render_risk_threshold_sidebar,
    safe_load_portfolio,
    style_plotly_chart,
)
from utils.helpers import format_currency, format_percentage

st.set_page_config(page_title="Churn Analysis | Churn Intelligence", page_icon="🔍", layout="wide")
inject_custom_css()
low_thresh, high_thresh = render_risk_threshold_sidebar()

df = safe_load_portfolio(low_thresh, high_thresh)
if df is None or df.empty:
    render_page_header(
        title="Exploratory Churn Analysis",
        subtitle="Slice customer segments interactively to uncover behavioral and billing churn drivers.",
        eyebrow="Segment Explorer",
    )
    st.stop()

render_page_header(
    title="Exploratory Churn Analysis",
    subtitle="Slice subscriber cohorts across contract, service, payment, tenure, and pricing dimensions to pinpoint churn drivers.",
    eyebrow="Segment Explorer",
    status_text=f"{len(df):,} Total Records",
    status_tone="violet",
)

if "Churn" not in df.columns or df["Churn"].isna().all():
    st.warning("Historical `Churn` label is not present in the active dataset; showing predicted risk patterns.")

# Interactive Filters
with st.container(border=True):
    st.markdown("**Segment Filters**")
    f1, f2, f3, f4 = st.columns(4)
    contracts = sorted(df["Contract"].dropna().unique().tolist())
    genders = sorted(df["gender"].dropna().unique().tolist())
    internet_services = sorted(df["InternetService"].dropna().unique().tolist())
    payment_methods = sorted(df["PaymentMethod"].dropna().unique().tolist())

    sel_contracts = f1.multiselect("Contract", contracts, default=contracts)
    sel_genders = f2.multiselect("Gender", genders, default=genders)
    sel_internet = f3.multiselect("Internet Service", internet_services, default=internet_services)
    sel_payment = f4.multiselect("Payment Method", payment_methods, default=payment_methods)

    s1, s2 = st.columns(2)
    min_tenure, max_tenure = int(df["tenure"].min()), int(df["tenure"].max())
    min_charge, max_charge = float(df["MonthlyCharges"].min()), float(df["MonthlyCharges"].max())

    tenure_range = s1.slider(
        "Tenure Range (Months)",
        min_value=min_tenure,
        max_value=max(max_tenure, min_tenure + 1),
        value=(min_tenure, max_tenure),
    )
    charge_range = s2.slider(
        "Monthly Charges Range ($)",
        min_value=float(round(min_charge, 0)),
        max_value=float(round(max_charge + 1, 0)),
        value=(float(round(min_charge, 0)), float(round(max_charge + 1, 0))),
    )

filtered = df[
    df["Contract"].isin(sel_contracts)
    & df["gender"].isin(sel_genders)
    & df["InternetService"].isin(sel_internet)
    & df["PaymentMethod"].isin(sel_payment)
    & df["tenure"].between(tenure_range[0], tenure_range[1])
    & df["MonthlyCharges"].between(charge_range[0], charge_range[1])
].copy()

if filtered.empty:
    st.warning("No customers match the selected filters. Adjust filter selections above.")
    st.stop()

# Filtered KPI summary
has_churn = "Churn" in filtered.columns and filtered["Churn"].notna().any()
share_pct = len(filtered) / len(df) * 100.0
render_kpi_row(
    [
        {
            "label": "Filtered Segment",
            "value": f"{len(filtered):,}",
            "sublabel": f"{share_pct:.1f}% of total portfolio",
            "accent": "blue",
            "icon": "🔎",
        },
        {
            "label": "Segment Churn Rate" if has_churn else "Avg Predicted Risk",
            "value": format_percentage(float(filtered["Churn"].mean()))
            if has_churn
            else format_percentage(float(filtered["churn_probability"].mean())),
            "sublabel": "Observed segment attrition" if has_churn else "Model probability mean",
            "accent": "rose",
            "icon": "📉",
        },
        {
            "label": "Average Tenure",
            "value": f"{filtered['tenure'].mean():.1f} mo",
            "sublabel": f"Range: {int(filtered['tenure'].min())}–{int(filtered['tenure'].max())} mo",
            "accent": "emerald",
            "icon": "⏱️",
        },
        {
            "label": "Avg Monthly Charges",
            "value": format_currency(float(filtered["MonthlyCharges"].mean())),
            "sublabel": f"Total MRR: {format_currency(float(filtered['MonthlyCharges'].sum()))}",
            "accent": "violet",
            "icon": "💳",
        },
    ]
)

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

# Dimensional Churn Charts
tab1, tab2, tab3 = st.tabs(["Categorical Drivers", "Distributions & Spread", "Correlations & Associations"])

with tab1:
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        with st.container(border=True):
            fig = plot_churn_rate_by_dimension(filtered, "InternetService", "Churn Rate by Internet Service")
            style_plotly_chart(fig, height=360)
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
    with r1c2:
        with st.container(border=True):
            fig = plot_churn_rate_by_dimension(filtered, "PaymentMethod", "Churn Rate by Payment Method")
            style_plotly_chart(fig, height=360)
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        with st.container(border=True):
            fig = plot_churn_rate_by_dimension(filtered, "OnlineSecurity", "Churn Rate by Online Security Add-On")
            style_plotly_chart(fig, height=360)
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
    with r2c2:
        with st.container(border=True):
            work_senior = filtered.copy()
            work_senior["SeniorStatus"] = work_senior["SeniorCitizen"].map({1: "Senior Citizen", 0: "Non-Senior"})
            fig = plot_churn_rate_by_dimension(work_senior, "SeniorStatus", "Churn Rate by Senior Citizen Status")
            style_plotly_chart(fig, height=360)
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

with tab2:
    d1, d2 = st.columns(2)
    with d1:
        with st.container(border=True):
            fig_ten = plot_tenure_distribution(filtered)
            style_plotly_chart(fig_ten, height=360)
            fig_ten.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text=""))
            st.plotly_chart(fig_ten, use_container_width=True)
    with d2:
        with st.container(border=True):
            fig_chg = plot_monthly_charges_distribution(filtered)
            style_plotly_chart(fig_chg, height=360)
            fig_chg.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text=""))
            st.plotly_chart(fig_chg, use_container_width=True)

    with st.container(border=True):
        fig_box = px.box(
            filtered,
            x="Contract",
            y="MonthlyCharges",
            color=filtered["Churn"].map({1: "Churned", 0: "Retained"}) if has_churn else "risk_category",
            title="Monthly Charges Spread by Contract and Churn Status",
            color_discrete_map={
                "Retained": "#10B981",
                "Churned": "#EF4444",
                "Low Risk": "#10B981",
                "Medium Risk": "#F59E0B",
                "High Risk": "#EF4444",
            },
            labels={"MonthlyCharges": "Monthly Charges ($)"},
        )
        style_plotly_chart(fig_box, height=390)
        fig_box.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text=""))
        st.plotly_chart(fig_box, use_container_width=True)

with tab3:
    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            fig_corr = plot_correlation_heatmap(filtered)
            style_plotly_chart(fig_corr, height=420)
            st.plotly_chart(fig_corr, use_container_width=True)
    with c_right:
        with st.container(border=True):
            assoc_df = compute_association_analysis(filtered)
            if not assoc_df.empty:
                fig_assoc = px.bar(
                    assoc_df.head(12).iloc[::-1],
                    x="AssociationStrength",
                    y="Feature",
                    color="Metric",
                    orientation="h",
                    color_discrete_map={"Cramér's V": "#2563EB", "Pearson r": "#7C3AED"},
                    title="Top Feature Associations with Churn (Cramér's V / Pearson r)",
                    labels={"AssociationStrength": "Association Strength", "Feature": ""},
                )
                style_plotly_chart(fig_assoc, height=420)
                fig_assoc.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text=""))
                st.plotly_chart(fig_assoc, use_container_width=True)
            else:
                st.info("Association analysis requires historical Churn labels.")
