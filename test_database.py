"""Tests for SQLite schema initialization, ingestion, predictions storage, and SQL KPIs."""

from __future__ import annotations

import pandas as pd

from database.db import (
    get_churn_by_contract,
    get_engine,
    get_executive_kpis,
    get_joined_customer_view,
    get_revenue_at_risk_by_category,
    ingest_customer_data,
    init_db,
    save_predictions,
)
from src.data_cleaning import clean_telco_data
from utils.helpers import categorize_risk_series, estimate_revenue_at_risk


def test_database_roundtrip_and_sql_queries(tmp_path, sample_telco_df):
    db_file = tmp_path / "test_churn.db"
    engine = get_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(engine)

    cleaned, _ = clean_telco_data(sample_telco_df, include_target=True)
    inserted = ingest_customer_data(cleaned, engine=engine)
    assert inserted == len(cleaned)

    probs = pd.Series([0.20, 0.15, 0.78, 0.10, 0.85, 0.08])
    pred_df = pd.DataFrame(
        {
            "customerID": cleaned["customerID"],
            "churn_probability": probs,
            "predicted_churn": (probs >= 0.5).astype(int),
            "risk_category": categorize_risk_series(probs),
            "estimated_revenue_at_risk": estimate_revenue_at_risk(cleaned["MonthlyCharges"], probs),
        }
    )
    saved = save_predictions(pred_df, model_name="TestModel", engine=engine)
    assert saved == len(cleaned)

    kpis = get_executive_kpis(engine=engine)
    assert kpis["total_customers"] == 6
    assert kpis["churned_customers"] == 2
    assert kpis["high_risk_customers"] == 2
    assert kpis["estimated_revenue_at_risk"] > 0

    by_contract = get_churn_by_contract(engine=engine)
    assert not by_contract.empty
    assert "Contract" in by_contract.columns

    rev_cat = get_revenue_at_risk_by_category(engine=engine)
    assert not rev_cat.empty
    assert "High Risk" in rev_cat["RiskCategory"].values

    joined = get_joined_customer_view(engine=engine)
    assert len(joined) == 6
    assert "churn_probability" in joined.columns
