"""Page 3: Customer Risk Prediction, Local Explainability, and CSV Upload Scoring."""

from __future__ import annotations

import html

import plotly.express as px
import streamlit as st

from src.business_insights import get_customer_retention_actions
from src.data_loader import DatasetLoadError
from src.explainability import explain_individual_customer
from src.predict import ModelNotFoundError, PredictionError, predict_from_uploaded_csv
from utils.dashboard_ui import (
    get_cached_model,
    inject_custom_css,
    render_info_banner,
    render_kpi_row,
    render_page_header,
    render_profile_grid,
    render_risk_threshold_sidebar,
    risk_badge_html,
    safe_load_portfolio,
    style_plotly_chart,
)
from utils.helpers import format_currency, format_percentage

st.set_page_config(page_title="Customer Risk | Churn Intelligence", page_icon="🎯", layout="wide")
inject_custom_css()
low_thresh, high_thresh = render_risk_threshold_sidebar()

render_page_header(
    title="Customer Risk Prediction & Scoring",
    subtitle="Inspect account-level churn probabilities, examine SHAP local drivers, or score a new CSV batch.",
    eyebrow="Predictive Scoring & Explainability",
    status_text=f"High Risk ≥ {int(high_thresh * 100)}%",
    status_tone="rose",
)

tab_portfolio, tab_upload = st.tabs(["Portfolio Customer Risk Explorer", "Batch CSV Scoring"])

with tab_portfolio:
    df = safe_load_portfolio(low_thresh, high_thresh)
    if df is not None and not df.empty:
        with st.container(border=True):
            st.markdown("**Filter & Sort Portfolio**")
            f1, f2, f3, f4 = st.columns([2, 1.5, 1.5, 1.5])
            search_id = f1.text_input("Search Customer ID", placeholder="e.g. 7590-VHVEG")
            risk_filter = f2.multiselect(
                "Risk Category",
                ["High Risk", "Medium Risk", "Low Risk"],
                default=["High Risk", "Medium Risk", "Low Risk"],
            )
            contract_filter = f3.multiselect(
                "Contract Type",
                sorted(df["Contract"].dropna().unique().tolist()),
                default=sorted(df["Contract"].dropna().unique().tolist()),
            )
            sort_col = f4.selectbox(
                "Sort By",
                ["churn_probability", "estimated_revenue_at_risk", "MonthlyCharges", "tenure"],
                index=0,
            )
            quick_high = st.toggle("Show High-Risk Customers Only", value=False)

        view_df = df[df["Contract"].isin(contract_filter)].copy()
        if quick_high:
            view_df = view_df[view_df["risk_category"] == "High Risk"]
        else:
            view_df = view_df[view_df["risk_category"].isin(risk_filter)]

        if search_id.strip():
            view_df = view_df[
                view_df["customerID"].astype(str).str.contains(search_id.strip(), case=False, na=False)
            ]

        view_df = view_df.sort_values(sort_col, ascending=False).reset_index(drop=True)

        render_kpi_row(
            [
                {
                    "label": "Matching Accounts",
                    "value": f"{len(view_df):,}",
                    "sublabel": f"{(len(view_df) / len(df) * 100):.1f}% of portfolio",
                    "accent": "blue",
                    "icon": "👥",
                },
                {
                    "label": "Avg Churn Probability",
                    "value": format_percentage(float(view_df["churn_probability"].mean())) if not view_df.empty else "0.0%",
                    "sublabel": "Mean predicted risk score",
                    "accent": "amber",
                    "icon": "🎯",
                },
                {
                    "label": "Est. Rev. at Risk (Filtered)",
                    "value": format_currency(float(view_df["estimated_revenue_at_risk"].sum())) if not view_df.empty else "$0.00",
                    "sublabel": "Monthly probabilistic exposure",
                    "accent": "rose",
                    "icon": "⚠️",
                },
            ]
        )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        display_cols = [
            "customerID",
            "Contract",
            "tenure",
            "InternetService",
            "PaymentMethod",
            "MonthlyCharges",
            "churn_probability",
            "risk_category",
            "estimated_revenue_at_risk",
        ]
        display_cols = [c for c in display_cols if c in view_df.columns]

        table_df = view_df[display_cols].copy()
        if "churn_probability" in table_df.columns:
            table_df["churn_probability_pct"] = (table_df["churn_probability"] * 100.0).round(1)
            table_cols = [
                c if c != "churn_probability" else "churn_probability_pct"
                for c in display_cols
            ]
        else:
            table_cols = display_cols

        with st.container(border=True):
            h_left, h_right = st.columns([3, 1])
            h_left.markdown("**Scored Subscriber Directory**")
            with h_right:
                csv_bytes = view_df[display_cols].to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Export Filtered CSV",
                    data=csv_bytes,
                    file_name="customer_churn_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            st.dataframe(
                table_df[table_cols],
                use_container_width=True,
                hide_index=True,
                height=340,
                column_config={
                    "customerID": st.column_config.TextColumn("Customer ID"),
                    "Contract": st.column_config.TextColumn("Contract"),
                    "tenure": st.column_config.NumberColumn("Tenure (mo)", format="%d"),
                    "InternetService": st.column_config.TextColumn("Internet"),
                    "PaymentMethod": st.column_config.TextColumn("Payment Method"),
                    "MonthlyCharges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
                    "churn_probability_pct": st.column_config.ProgressColumn(
                        "Churn Risk (%)",
                        format="%.1f%%",
                        min_value=0.0,
                        max_value=100.0,
                    ),
                    "risk_category": st.column_config.TextColumn("Risk Tier"),
                    "estimated_revenue_at_risk": st.column_config.NumberColumn("Est. Rev. Risk ($/mo)", format="$%.2f"),
                },
            )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        st.markdown(
            '<div class="section-head">'
            '<span class="section-title">Customer 360° Inspection & SHAP Explanation</span>'
            '<span class="section-caption">Local feature attributions and tailored retention plan</span>'
            "</div>",
            unsafe_allow_html=True,
        )

        if not view_df.empty:
            selected_cid = st.selectbox(
                "Select Customer ID to Inspect",
                options=view_df["customerID"].head(200).tolist(),
                help="Showing up to top 200 sorted customers matching your filter.",
            )
            cust_row_df = view_df[view_df["customerID"] == selected_cid].iloc[[0]]
            cust_row = cust_row_df.iloc[0]
            risk_cat = str(cust_row["risk_category"])
            risk_accent = {"High Risk": "rose", "Medium Risk": "amber", "Low Risk": "emerald"}.get(risk_cat, "blue")

            render_kpi_row(
                [
                    {
                        "label": "Churn Probability",
                        "value": format_percentage(float(cust_row["churn_probability"])),
                        "sublabel": f"Account {selected_cid}",
                        "accent": risk_accent,
                        "icon": "🎯",
                    },
                    {
                        "label": "Risk Tier",
                        "value": risk_cat,
                        "sublabel": f"Contract: {cust_row.get('Contract', 'N/A')}",
                        "accent": risk_accent,
                        "icon": "🏷️",
                    },
                    {
                        "label": "Monthly Charges",
                        "value": format_currency(float(cust_row["MonthlyCharges"])),
                        "sublabel": f"Tenure: {int(cust_row.get('tenure', 0))} months",
                        "accent": "blue",
                        "icon": "💳",
                    },
                    {
                        "label": "Est. Monthly Rev. Risk",
                        "value": format_currency(float(cust_row["estimated_revenue_at_risk"])),
                        "sublabel": "Probabilistic monthly exposure",
                        "accent": "violet",
                        "icon": "💰",
                    },
                ]
            )

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            col_exp, col_act = st.columns([1.35, 1])

            with col_exp:
                with st.container(border=True):
                    try:
                        model = get_cached_model()
                        explanation = explain_individual_customer(model, cust_row_df, background_df=df)
                        contrib_df = explanation["contributions"]
                        st.markdown(f"**Local Risk Drivers** · `{explanation['method']}`")
                        if not contrib_df.empty:
                            plot_df = contrib_df.iloc[::-1]
                            fig_local = px.bar(
                                plot_df,
                                x="Impact",
                                y="Feature",
                                color="Direction",
                                orientation="h",
                                color_discrete_map={
                                    "Increases Churn Risk": "#EF4444",
                                    "Decreases Churn Risk": "#10B981",
                                },
                                title=f"Feature Attribution for {selected_cid}",
                                labels={"Impact": "SHAP Contribution", "Feature": ""},
                            )
                            style_plotly_chart(fig_local, height=400)
                            fig_local.update_layout(
                                legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, title_text="")
                            )
                            st.plotly_chart(fig_local, use_container_width=True)
                    except Exception as exc:
                        st.warning(f"Local explanation unavailable: {exc}")

            with col_act:
                with st.container(border=True):
                    st.markdown(
                        f"**Subscriber Profile** &nbsp; {risk_badge_html(risk_cat)}",
                        unsafe_allow_html=True,
                    )
                    render_profile_grid(
                        [
                            ("Contract", cust_row.get("Contract", "N/A")),
                            ("Tenure", f"{int(cust_row.get('tenure', 0))} months"),
                            ("Internet Service", cust_row.get("InternetService", "N/A")),
                            ("Online Security", cust_row.get("OnlineSecurity", "N/A")),
                            ("Tech Support", cust_row.get("TechSupport", "N/A")),
                            ("Payment Method", cust_row.get("PaymentMethod", "N/A")),
                            ("Paperless Billing", cust_row.get("PaperlessBilling", "N/A")),
                            ("Senior Citizen", "Yes" if int(cust_row.get("SeniorCitizen", 0)) == 1 else "No"),
                        ]
                    )
                    st.markdown("**Recommended Retention Actions**")
                    actions_html = "".join(
                        f'<div class="action-item">{html.escape(str(action))}</div>'
                        for action in get_customer_retention_actions(cust_row)
                    )
                    st.markdown(actions_html, unsafe_allow_html=True)

with tab_upload:
    with st.container(border=True):
        st.markdown("**Batch Score an Uploaded Customer CSV**")
        render_info_banner(
            "Schema Info",
            "Upload a CSV matching the IBM Telco schema. Column case/spaces are normalized automatically, and <code>Churn</code> is optional for inference.",
            tone="info",
        )
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        try:
            model = get_cached_model()
            scored_df, warnings = predict_from_uploaded_csv(
                uploaded_file,
                model=model,
                low_threshold=low_thresh,
                high_threshold=high_thresh,
            )
            for warn in warnings:
                st.warning(warn)

            st.success(f"Successfully scored {len(scored_df):,} customer records.")

            render_kpi_row(
                [
                    {"label": "Uploaded Records", "value": f"{len(scored_df):,}", "accent": "blue", "icon": "📄"},
                    {"label": "High-Risk Count", "value": f"{int((scored_df['risk_category'] == 'High Risk').sum()):,}", "accent": "rose", "icon": "🚨"},
                    {"label": "Predicted Churners", "value": f"{int(scored_df['predicted_churn'].sum()):,}", "accent": "amber", "icon": "🎯"},
                    {"label": "Est. Rev. at Risk / Mo", "value": format_currency(float(scored_df["estimated_revenue_at_risk"].sum())), "accent": "violet", "icon": "💰"},
                ]
            )

            st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
            out_cols = [
                "customerID",
                "churn_probability",
                "predicted_churn_label",
                "risk_category",
                "MonthlyCharges",
                "estimated_revenue_at_risk",
                "Contract",
                "tenure",
                "InternetService",
            ]
            out_cols = [c for c in out_cols if c in scored_df.columns]
            up_table = scored_df[out_cols].copy()
            if "churn_probability" in up_table.columns:
                up_table["churn_probability_pct"] = (up_table["churn_probability"] * 100.0).round(1)
                up_cols = [c if c != "churn_probability" else "churn_probability_pct" for c in out_cols]
            else:
                up_cols = out_cols

            with st.container(border=True):
                st.dataframe(
                    up_table[up_cols],
                    use_container_width=True,
                    hide_index=True,
                    height=340,
                    column_config={
                        "customerID": st.column_config.TextColumn("Customer ID"),
                        "churn_probability_pct": st.column_config.ProgressColumn(
                            "Churn Risk (%)", format="%.1f%%", min_value=0.0, max_value=100.0
                        ),
                        "predicted_churn_label": st.column_config.TextColumn("Prediction"),
                        "risk_category": st.column_config.TextColumn("Risk Tier"),
                        "MonthlyCharges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
                        "estimated_revenue_at_risk": st.column_config.NumberColumn("Est. Rev. Risk ($/mo)", format="$%.2f"),
                    },
                )
                st.download_button(
                    "Download Scored Predictions (CSV)",
                    data=scored_df.to_csv(index=False).encode("utf-8"),
                    file_name="uploaded_churn_predictions.csv",
                    mime="text/csv",
                    type="primary",
                )
        except (DatasetLoadError, ModelNotFoundError, PredictionError) as exc:
            st.error(f"Could not process uploaded file: {exc}")
        except Exception as exc:
            st.error(f"Unexpected upload error: {exc}")
