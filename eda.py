"""Exploratory Data Analysis (EDA) and statistical association utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import chi2_contingency

import config
from utils.helpers import save_json


def _add_eda_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """Create readable buckets for tenure and monthly charges for EDA reporting."""
    work = df.copy()
    if "tenure" in work.columns:
        work["TenureBucket"] = pd.cut(
            pd.to_numeric(work["tenure"], errors="coerce").fillna(0),
            bins=[-0.01, 12, 24, 48, np.inf],
            labels=["0-12 Months", "13-24 Months", "25-48 Months", "49+ Months"],
        ).astype(str)
    if "MonthlyCharges" in work.columns:
        work["MonthlyChargeTier"] = pd.cut(
            pd.to_numeric(work["MonthlyCharges"], errors="coerce").fillna(0),
            bins=[-0.01, 35, 70, 95, np.inf],
            labels=["Low (<$35)", "Moderate ($35-$70)", "High ($70-$95)", "Premium (>$95)"],
        ).astype(str)
    if "SeniorCitizen" in work.columns:
        work["SeniorCitizenLabel"] = work["SeniorCitizen"].map({1: "Senior Citizen", 0: "Non-Senior"}).fillna("Unknown")
    if "Churn" in work.columns:
        work["ChurnLabel"] = work["Churn"].map({1: "Churned", 0: "Retained", "Yes": "Churned", "No": "Retained"}).fillna("Unknown")
        work["ChurnNumeric"] = pd.to_numeric(
            work["Churn"].replace({"Yes": 1, "No": 0}), errors="coerce"
        )
    return work


def compute_cramers_v(series_a: pd.Series, series_b: pd.Series) -> float:
    """Calculate Cramér's V association statistic (0 to 1) between two categorical series."""
    table = pd.crosstab(series_a, series_b)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    chi2, _, _, _ = chi2_contingency(table)
    n = table.sum().sum()
    if n == 0:
        return 0.0
    phi2 = chi2 / n
    r, k = table.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(n - 1, 1))
    rcorr = r - ((r - 1) ** 2) / max(n - 1, 1)
    kcorr = k - ((k - 1) ** 2) / max(n - 1, 1)
    denom = min((kcorr - 1), (rcorr - 1))
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else 0.0


def churn_breakdown(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute customer count, churn count, churn rate %, and avg monthly charges by group."""
    work = _add_eda_buckets(df)
    if group_col not in work.columns or "ChurnNumeric" not in work.columns:
        return pd.DataFrame()
    grouped = (
        work.groupby(group_col, dropna=False)
        .agg(
            Customers=(group_col, "count"),
            Churned=("ChurnNumeric", "sum"),
            ChurnRate=("ChurnNumeric", "mean"),
            AvgMonthlyCharges=("MonthlyCharges", "mean"),
            AvgTenure=("tenure", "mean"),
        )
        .reset_index()
    )
    grouped["ChurnRatePct"] = (grouped["ChurnRate"] * 100.0).round(2)
    grouped["AvgMonthlyCharges"] = grouped["AvgMonthlyCharges"].round(2)
    grouped["AvgTenure"] = grouped["AvgTenure"].round(1)
    return grouped.sort_values("ChurnRatePct", ascending=False).reset_index(drop=True)


def compute_association_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Cramér's V and Pearson correlations against Churn."""
    work = _add_eda_buckets(df)
    if "ChurnNumeric" not in work.columns or work["ChurnNumeric"].isna().all():
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for col in config.CATEGORICAL_COLUMNS + ["SeniorCitizenLabel", "TenureBucket", "MonthlyChargeTier"]:
        if col in work.columns:
            score = compute_cramers_v(work[col].fillna("Missing"), work["ChurnNumeric"])
            rows.append({"Feature": col, "Metric": "Cramér's V", "AssociationStrength": round(score, 4)})

    for col in ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]:
        if col in work.columns:
            valid = work[[col, "ChurnNumeric"]].dropna()
            if len(valid) > 2 and valid[col].std() > 0:
                corr = float(valid[col].corr(valid["ChurnNumeric"]))
                rows.append(
                    {
                        "Feature": col,
                        "Metric": "Pearson r",
                        "AssociationStrength": round(abs(corr), 4),
                        "SignedCorrelation": round(corr, 4),
                    }
                )

    result = pd.DataFrame(rows).sort_values("AssociationStrength", ascending=False).reset_index(drop=True)
    return result


def generate_eda_summary(df: pd.DataFrame, save_reports: bool = True) -> dict[str, Any]:
    """Run full EDA breakdown and optionally persist report artifacts to reports/."""
    work = _add_eda_buckets(df)
    total_customers = int(len(work))
    churned = int(work["ChurnNumeric"].sum()) if "ChurnNumeric" in work.columns else 0
    overall_churn_rate = float(work["ChurnNumeric"].mean()) if "ChurnNumeric" in work.columns else 0.0

    dimensions = [
        ("gender", "churn_by_gender"),
        ("Contract", "churn_by_contract"),
        ("TenureBucket", "churn_by_tenure"),
        ("InternetService", "churn_by_internet_service"),
        ("PaymentMethod", "churn_by_payment_method"),
        ("MonthlyChargeTier", "churn_by_monthly_charges"),
        ("SeniorCitizenLabel", "churn_by_senior_citizen"),
    ]

    summary: dict[str, Any] = {
        "overall": {
            "total_customers": total_customers,
            "churned_customers": churned,
            "retained_customers": total_customers - churned,
            "overall_churn_rate_pct": round(overall_churn_rate * 100.0, 2),
            "avg_monthly_charges": round(float(work["MonthlyCharges"].mean()), 2),
            "median_monthly_charges": round(float(work["MonthlyCharges"].median()), 2),
            "avg_tenure_months": round(float(work["tenure"].mean()), 1),
            "median_tenure_months": round(float(work["tenure"].median()), 1),
        }
    }

    for col, key in dimensions:
        bd = churn_breakdown(work, col)
        summary[key] = bd.to_dict(orient="records")

    assoc_df = compute_association_analysis(work)
    summary["feature_associations"] = assoc_df.to_dict(orient="records")

    if save_reports:
        save_json(summary, config.EDA_SUMMARY_PATH)
        # Export key interactive Plotly HTML charts to reports/
        fig_contract = plot_churn_rate_by_dimension(work, "Contract", "Churn Rate by Contract Type")
        fig_contract.write_html(str(config.REPORTS_DIR / "eda_churn_by_contract.html"))
        fig_tenure = plot_tenure_distribution(work)
        fig_tenure.write_html(str(config.REPORTS_DIR / "eda_tenure_distribution.html"))
        fig_charges = plot_monthly_charges_distribution(work)
        fig_charges.write_html(str(config.REPORTS_DIR / "eda_monthly_charges_distribution.html"))

    return summary


def plot_churn_rate_by_dimension(df: pd.DataFrame, dimension: str, title: str) -> go.Figure:
    """Create an interactive Plotly bar chart showing churn rate % and customer volume."""
    bd = churn_breakdown(df, dimension)
    fig = px.bar(
        bd,
        x=dimension,
        y="ChurnRatePct",
        text="ChurnRatePct",
        color="ChurnRatePct",
        color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
        hover_data={"Customers": True, "Churned": True, "AvgMonthlyCharges": ":.2f"},
        title=title,
        labels={"ChurnRatePct": "Churn Rate (%)", dimension: dimension},
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        template="plotly_white",
        coloraxis_showscale=False,
        yaxis_range=[0, max(bd["ChurnRatePct"].max() * 1.18, 10) if not bd.empty else 100],
        margin=dict(t=55, b=40, l=40, r=20),
    )
    return fig


def plot_tenure_distribution(df: pd.DataFrame) -> go.Figure:
    """Create overlapping histogram of customer tenure split by churn status."""
    work = _add_eda_buckets(df)
    fig = px.histogram(
        work,
        x="tenure",
        color="ChurnLabel",
        barmode="overlay",
        nbins=30,
        color_discrete_map={"Retained": "#10B981", "Churned": "#EF4444"},
        title="Customer Tenure Distribution by Churn Status",
        labels={"tenure": "Tenure (Months)", "ChurnLabel": "Status"},
        opacity=0.72,
    )
    fig.update_layout(template="plotly_white", margin=dict(t=55, b=40, l=40, r=20))
    return fig


def plot_monthly_charges_distribution(df: pd.DataFrame) -> go.Figure:
    """Create violin/box distribution of monthly charges split by churn status."""
    work = _add_eda_buckets(df)
    fig = px.histogram(
        work,
        x="MonthlyCharges",
        color="ChurnLabel",
        barmode="overlay",
        nbins=30,
        color_discrete_map={"Retained": "#2563EB", "Churned": "#EF4444"},
        title="Monthly Charges Distribution by Churn Status",
        labels={"MonthlyCharges": "Monthly Charges ($)", "ChurnLabel": "Status"},
        opacity=0.72,
    )
    fig.update_layout(template="plotly_white", margin=dict(t=55, b=40, l=40, r=20))
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Plot correlation matrix for numeric features and churn target."""
    work = _add_eda_buckets(df)
    cols = [c for c in ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "ChurnNumeric"] if c in work.columns]
    corr = work[cols].corr().round(3)
    rename_map = {"ChurnNumeric": "Churn"}
    corr = corr.rename(index=rename_map, columns=rename_map)
    fig = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Numeric Feature Correlation Matrix",
    )
    fig.update_layout(template="plotly_white", margin=dict(t=55, b=40, l=40, r=20))
    return fig
