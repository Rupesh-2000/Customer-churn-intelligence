"""Business analytics, revenue-at-risk estimation, and data-driven retention recommendations."""

from __future__ import annotations

from typing import Any

import pandas as pd

import config


def compute_revenue_at_risk_metrics(pred_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize estimated monthly revenue at risk across portfolio, contract, and risk tiers.

    Note: Estimated Monthly Revenue at Risk = MonthlyCharges * ChurnProbability.
    This is a probabilistic exposure estimate, not confirmed actual lost revenue.
    """
    if pred_df.empty:
        return {
            "total_monthly_revenue": 0.0,
            "total_estimated_revenue_at_risk": 0.0,
            "revenue_at_risk_pct": 0.0,
            "by_contract": pd.DataFrame(),
            "by_risk_category": pd.DataFrame(),
            "top_customers": pd.DataFrame(),
        }

    work = pred_df.copy()
    work["MonthlyCharges"] = pd.to_numeric(work["MonthlyCharges"], errors="coerce").fillna(0.0)
    work["estimated_revenue_at_risk"] = pd.to_numeric(
        work["estimated_revenue_at_risk"], errors="coerce"
    ).fillna(0.0)

    total_rev = float(work["MonthlyCharges"].sum())
    total_risk = float(work["estimated_revenue_at_risk"].sum())
    risk_pct = (total_risk / total_rev * 100.0) if total_rev > 0 else 0.0

    by_contract = (
        work.groupby("Contract", dropna=False)
        .agg(
            Customers=(config.ID_COLUMN, "count"),
            AvgChurnProb=("churn_probability", "mean"),
            MonthlyRevenue=("MonthlyCharges", "sum"),
            EstimatedRevenueAtRisk=("estimated_revenue_at_risk", "sum"),
        )
        .reset_index()
        .sort_values("EstimatedRevenueAtRisk", ascending=False)
    )
    by_contract["AvgChurnProbPct"] = (by_contract["AvgChurnProb"] * 100.0).round(2)
    by_contract["MonthlyRevenue"] = by_contract["MonthlyRevenue"].round(2)
    by_contract["EstimatedRevenueAtRisk"] = by_contract["EstimatedRevenueAtRisk"].round(2)

    by_risk = (
        work.groupby("risk_category", dropna=False)
        .agg(
            Customers=(config.ID_COLUMN, "count"),
            AvgChurnProb=("churn_probability", "mean"),
            MonthlyRevenue=("MonthlyCharges", "sum"),
            EstimatedRevenueAtRisk=("estimated_revenue_at_risk", "sum"),
        )
        .reset_index()
        .sort_values("EstimatedRevenueAtRisk", ascending=False)
    )
    by_risk["AvgChurnProbPct"] = (by_risk["AvgChurnProb"] * 100.0).round(2)
    by_risk["MonthlyRevenue"] = by_risk["MonthlyRevenue"].round(2)
    by_risk["EstimatedRevenueAtRisk"] = by_risk["EstimatedRevenueAtRisk"].round(2)

    display_cols = [
        c
        for c in [
            config.ID_COLUMN,
            "Contract",
            "tenure",
            "InternetService",
            "MonthlyCharges",
            "churn_probability",
            "risk_category",
            "estimated_revenue_at_risk",
        ]
        if c in work.columns
    ]
    top_customers = (
        work.sort_values("estimated_revenue_at_risk", ascending=False)
        .head(20)[display_cols]
        .reset_index(drop=True)
    )

    return {
        "total_monthly_revenue": round(total_rev, 2),
        "total_estimated_revenue_at_risk": round(total_risk, 2),
        "revenue_at_risk_pct": round(risk_pct, 2),
        "by_contract": by_contract,
        "by_risk_category": by_risk,
        "top_customers": top_customers,
    }


def generate_segment_recommendations(pred_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Derive targeted retention strategies directly from observed risk segments in the dataset."""
    if pred_df.empty:
        return []

    work = pred_df.copy()
    work["tenure"] = pd.to_numeric(work["tenure"], errors="coerce").fillna(0)
    work["MonthlyCharges"] = pd.to_numeric(work["MonthlyCharges"], errors="coerce").fillna(0)

    high_charge_cutoff = float(work["MonthlyCharges"].quantile(0.75))
    recommendations: list[dict[str, Any]] = []

    # Segment 1: High-risk Month-to-Month customers
    mtm_high = work[(work["Contract"] == "Month-to-month") & (work["risk_category"] == "High Risk")]
    if len(mtm_high) > 0:
        recommendations.append(
            {
                "Segment": "High-Risk Month-to-Month Subscribers",
                "CustomerCount": int(len(mtm_high)),
                "AvgChurnProbability": round(float(mtm_high["churn_probability"].mean()) * 100, 1),
                "EstimatedRevenueAtRisk": round(float(mtm_high["estimated_revenue_at_risk"].sum()), 2),
                "DataSignal": (
                    f"{len(mtm_high):,} Month-to-month accounts sit in the High Risk tier "
                    f"(avg predicted churn {mtm_high['churn_probability'].mean() * 100:.1f}%)."
                ),
                "RecommendedAction": (
                    "Offer a 12-month contract migration incentive (e.g., 10-15% bill credit for 3 months "
                    "or free speed/feature upgrade) to lock in commitment."
                ),
                "Priority": "Critical",
            }
        )

    # Segment 2: Early-tenure customers (0-12 months) at Medium/High risk
    early_risk = work[(work["tenure"] <= 12) & (work["risk_category"].isin(["High Risk", "Medium Risk"]))]
    if len(early_risk) > 0:
        recommendations.append(
            {
                "Segment": "Early-Tenure Accounts (0-12 Months)",
                "CustomerCount": int(len(early_risk)),
                "AvgChurnProbability": round(float(early_risk["churn_probability"].mean()) * 100, 1),
                "EstimatedRevenueAtRisk": round(float(early_risk["estimated_revenue_at_risk"].sum()), 2),
                "DataSignal": (
                    f"{len(early_risk):,} customers in their first year have elevated churn probability "
                    f"(avg {early_risk['churn_probability'].mean() * 100:.1f}%)."
                ),
                "RecommendedAction": (
                    "Trigger structured 30/60/90-day onboarding check-ins, proactive service setup reviews, "
                    "and early-tenure loyalty milestone rewards."
                ),
                "Priority": "High",
            }
        )

    # Segment 3: High Monthly Charges (top quartile) at elevated risk
    high_spend = work[
        (work["MonthlyCharges"] >= high_charge_cutoff)
        & (work["risk_category"].isin(["High Risk", "Medium Risk"]))
    ]
    if len(high_spend) > 0:
        recommendations.append(
            {
                "Segment": f"High Monthly Spend (>= ${high_charge_cutoff:.2f}/mo) At Risk",
                "CustomerCount": int(len(high_spend)),
                "AvgChurnProbability": round(float(high_spend["churn_probability"].mean()) * 100, 1),
                "EstimatedRevenueAtRisk": round(float(high_spend["estimated_revenue_at_risk"].sum()), 2),
                "DataSignal": (
                    f"{len(high_spend):,} top-quartile spenders carry "
                    f"${high_spend['estimated_revenue_at_risk'].sum():,.2f}/mo in estimated revenue at risk."
                ),
                "RecommendedAction": (
                    "Deploy personalized plan right-sizing, VIP bundle discounts, and dedicated account "
                    "specialist outreach before billing renewal."
                ),
                "Priority": "Critical",
            }
        )

    # Segment 4: Fiber optic / Internet users lacking OnlineSecurity & TechSupport
    no_support_fiber = work[
        (work["InternetService"] == "Fiber optic")
        & (work["OnlineSecurity"] != "Yes")
        & (work["TechSupport"] != "Yes")
        & (work["risk_category"].isin(["High Risk", "Medium Risk"]))
    ]
    if len(no_support_fiber) > 0:
        recommendations.append(
            {
                "Segment": "Unprotected Fiber Optic Users (No Security/Tech Support)",
                "CustomerCount": int(len(no_support_fiber)),
                "AvgChurnProbability": round(float(no_support_fiber["churn_probability"].mean()) * 100, 1),
                "EstimatedRevenueAtRisk": round(float(no_support_fiber["estimated_revenue_at_risk"].sum()), 2),
                "DataSignal": (
                    f"{len(no_support_fiber):,} at-risk Fiber optic customers lack both OnlineSecurity and "
                    "TechSupport add-ons, a strong historical churn driver."
                ),
                "RecommendedAction": (
                    "Provide a complimentary 3-month TechSupport & OnlineSecurity trial plus proactive "
                    "network quality diagnostics."
                ),
                "Priority": "High",
            }
        )

    # Segment 5: Electronic check payers without AutoPay
    echeck_risk = work[
        (work["PaymentMethod"] == "Electronic check")
        & (work["risk_category"].isin(["High Risk", "Medium Risk"]))
    ]
    if len(echeck_risk) > 0:
        recommendations.append(
            {
                "Segment": "Manual Electronic Check Payers at Risk",
                "CustomerCount": int(len(echeck_risk)),
                "AvgChurnProbability": round(float(echeck_risk["churn_probability"].mean()) * 100, 1),
                "EstimatedRevenueAtRisk": round(float(echeck_risk["estimated_revenue_at_risk"].sum()), 2),
                "DataSignal": (
                    f"{len(echeck_risk):,} at-risk accounts pay via manual Electronic check, which exhibits "
                    "substantially higher churn than automatic payment methods."
                ),
                "RecommendedAction": (
                    "Offer a one-time $10-$15 bill credit for switching to automatic bank transfer or credit card AutoPay."
                ),
                "Priority": "Medium",
            }
        )

    return sorted(recommendations, key=lambda r: r["EstimatedRevenueAtRisk"], reverse=True)


def get_customer_retention_actions(customer_row: pd.Series) -> list[str]:
    """Generate tailored retention actions for a single customer based on their actual profile."""
    actions: list[str] = []
    prob = float(customer_row.get("churn_probability", 0.0))
    contract = str(customer_row.get("Contract", ""))
    tenure = float(customer_row.get("tenure", 0))
    monthly = float(customer_row.get("MonthlyCharges", 0))
    internet = str(customer_row.get("InternetService", ""))
    tech_support = str(customer_row.get("TechSupport", ""))
    online_security = str(customer_row.get("OnlineSecurity", ""))
    payment = str(customer_row.get("PaymentMethod", ""))

    if contract == "Month-to-month" and prob >= 0.30:
        actions.append("Offer 1-year contract upgrade discount (10-15% promotional credit for 3 months).")
    if tenure <= 12 and prob >= 0.30:
        actions.append("Enroll in early-tenure onboarding care call and service satisfaction check-in.")
    if monthly >= 75 and prob >= 0.30:
        actions.append("Review bill composition and offer a customized bundle optimization to lower price friction.")
    if internet == "Fiber optic" and (tech_support != "Yes" or online_security != "Yes"):
        actions.append("Include complimentary TechSupport / OnlineSecurity bundle trial and line stability check.")
    if payment == "Electronic check" and prob >= 0.30:
        actions.append("Incentivize AutoPay enrollment with a one-time billing credit.")

    if not actions:
        actions.append("Maintain standard loyalty engagement and periodic satisfaction monitoring.")
    return actions
