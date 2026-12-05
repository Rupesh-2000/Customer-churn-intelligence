"""Batch and single-record churn prediction module with configurable risk thresholds."""

from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import config
from src.data_cleaning import clean_telco_data
from src.data_loader import DatasetLoadError, load_csv_safe, validate_and_standardize_df
from utils.helpers import categorize_risk_series, estimate_revenue_at_risk


class ModelNotFoundError(Exception):
    """Raised when the trained churn model artifact is missing."""


class PredictionError(Exception):
    """Raised when churn prediction fails due to invalid inputs or pipeline errors."""


def load_trained_model(model_path: Path | None = None) -> Any:
    """Load the serialized Scikit-learn prediction pipeline from disk."""
    path = Path(model_path) if model_path else config.MODEL_ARTIFACT_PATH
    if not path.exists():
        raise ModelNotFoundError(
            f"Trained model not found at '{path}'. Run `python -m src.train` first."
        )
    try:
        return joblib.load(path)
    except Exception as exc:
        raise PredictionError(f"Failed to load model from '{path}': {exc}") from exc


def predict_churn(
    df: pd.DataFrame,
    model: Any | None = None,
    low_threshold: float = config.DEFAULT_LOW_RISK_THRESHOLD,
    high_threshold: float = config.DEFAULT_HIGH_RISK_THRESHOLD,
    decision_threshold: float = 0.50,
) -> pd.DataFrame:
    """Generate churn probabilities, risk categories, and estimated revenue at risk.

    Returns a DataFrame containing original columns alongside prediction outputs:
      - customerID
      - churn_probability
      - predicted_churn
      - predicted_churn_label
      - risk_category
      - MonthlyCharges
      - estimated_revenue_at_risk
    """
    if df is None or df.empty:
        raise PredictionError("Input DataFrame is empty; cannot generate predictions.")
    if low_threshold >= high_threshold:
        raise PredictionError("Low risk threshold must be strictly less than High risk threshold.")

    pipeline = model if model is not None else load_trained_model()

    # Standardize and clean without dropping rows unless all values invalid
    is_valid, errors, _, standardized_df = validate_and_standardize_df(df, require_target=False)
    if not is_valid:
        raise PredictionError(" | ".join(errors))

    cleaned_df, _ = clean_telco_data(standardized_df, include_target=False, drop_duplicates=False)
    if cleaned_df.empty:
        raise PredictionError("No valid customer records remain after cleaning.")

    feature_cols = [c for c in config.REQUIRED_FEATURE_COLUMNS if c in cleaned_df.columns]
    X = cleaned_df[feature_cols].copy()

    try:
        probabilities = pipeline.predict_proba(X)[:, 1]
    except Exception as exc:
        raise PredictionError(f"Model inference failed: {exc}") from exc

    probabilities = np.clip(probabilities.astype(float), 0.0, 1.0)
    predicted_binary = (probabilities >= decision_threshold).astype(int)
    monthly_charges = pd.to_numeric(cleaned_df["MonthlyCharges"], errors="coerce").fillna(0.0)
    risk_categories = categorize_risk_series(
        probabilities, low_threshold=low_threshold, high_threshold=high_threshold
    )
    rev_at_risk = estimate_revenue_at_risk(monthly_charges, probabilities)

    result_df = cleaned_df.copy()
    result_df["churn_probability"] = np.round(probabilities, 4)
    result_df["predicted_churn"] = predicted_binary
    result_df["predicted_churn_label"] = np.where(predicted_binary == 1, "Yes", "No")
    result_df["risk_category"] = risk_categories.values
    result_df["estimated_revenue_at_risk"] = rev_at_risk.values

    # Ensure key prediction columns are clean and accessible
    return result_df


def predict_from_uploaded_csv(
    file_source: str | Path | BytesIO | StringIO,
    model: Any | None = None,
    low_threshold: float = config.DEFAULT_LOW_RISK_THRESHOLD,
    high_threshold: float = config.DEFAULT_HIGH_RISK_THRESHOLD,
) -> tuple[pd.DataFrame, list[str]]:
    """Load an uploaded CSV safely, validate schema, and run churn predictions."""
    try:
        raw_df = load_csv_safe(file_source)
        is_valid, errors, warnings, standardized_df = validate_and_standardize_df(
            raw_df, require_target=False
        )
        if not is_valid:
            raise PredictionError(" | ".join(errors))
        predictions_df = predict_churn(
            standardized_df,
            model=model,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
        )
        return predictions_df, warnings
    except (DatasetLoadError, ModelNotFoundError, PredictionError):
        raise
    except Exception as exc:
        raise PredictionError(f"Unexpected error during CSV prediction: {exc}") from exc
