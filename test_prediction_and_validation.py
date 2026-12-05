"""Tests for churn prediction, probability bounds, risk categorization, and CSV upload scoring."""

from __future__ import annotations

from io import BytesIO

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_cleaning import clean_telco_data
from src.feature_engineering import build_feature_and_preprocessing_pipeline
from src.predict import PredictionError, predict_churn, predict_from_uploaded_csv
from utils.helpers import categorize_risk, estimate_revenue_at_risk


@pytest.fixture
def fitted_dummy_pipeline(sample_telco_df) -> Pipeline:
    cleaned, _ = clean_telco_data(sample_telco_df, include_target=True)
    pipe = Pipeline(
        steps=[
            ("preprocessing", build_feature_and_preprocessing_pipeline()),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipe.fit(cleaned.drop(columns=["customerID", "Churn"]), cleaned["Churn"])
    return pipe


def test_risk_categorization_thresholds():
    assert categorize_risk(0.05) == "Low Risk"
    assert categorize_risk(0.299) == "Low Risk"
    assert categorize_risk(0.30) == "Medium Risk"
    assert categorize_risk(0.599) == "Medium Risk"
    assert categorize_risk(0.60) == "High Risk"
    assert categorize_risk(0.95) == "High Risk"

    # Custom thresholds
    assert categorize_risk(0.35, low_threshold=0.40, high_threshold=0.70) == "Low Risk"
    assert categorize_risk(0.65, low_threshold=0.40, high_threshold=0.70) == "Medium Risk"
    assert categorize_risk(0.75, low_threshold=0.40, high_threshold=0.70) == "High Risk"

    with pytest.raises(ValueError):
        categorize_risk(0.5, low_threshold=0.6, high_threshold=0.5)


def test_estimate_revenue_at_risk():
    assert estimate_revenue_at_risk(100.0, 0.5) == pytest.approx(50.0)
    assert estimate_revenue_at_risk(80.0, 0.25) == pytest.approx(20.0)


def test_predict_churn_outputs_valid_probabilities_and_columns(sample_telco_df, fitted_dummy_pipeline):
    input_df = sample_telco_df.drop(columns=["Churn"])
    result = predict_churn(input_df, model=fitted_dummy_pipeline)

    assert len(result) == len(input_df)
    for col in [
        "customerID",
        "churn_probability",
        "predicted_churn",
        "risk_category",
        "MonthlyCharges",
        "estimated_revenue_at_risk",
    ]:
        assert col in result.columns

    assert (result["churn_probability"] >= 0.0).all()
    assert (result["churn_probability"] <= 1.0).all()
    assert set(result["risk_category"].unique()).issubset({"Low Risk", "Medium Risk", "High Risk"})


def test_predict_from_uploaded_csv_valid_and_invalid(sample_telco_df, fitted_dummy_pipeline):
    csv_bytes = sample_telco_df.drop(columns=["Churn"]).to_csv(index=False).encode("utf-8")
    scored_df, _ = predict_from_uploaded_csv(BytesIO(csv_bytes), model=fitted_dummy_pipeline)
    assert len(scored_df) == len(sample_telco_df)

    # Invalid CSV missing required columns
    bad_bytes = BytesIO(b"customerID,MonthlyCharges\nC1,50.0\n")
    with pytest.raises(PredictionError):
        predict_from_uploaded_csv(bad_bytes, model=fitted_dummy_pipeline)
