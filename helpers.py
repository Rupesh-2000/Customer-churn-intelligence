"""Shared utility functions for formatting, validation, and risk scoring."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import config


def format_currency(value: float) -> str:
    """Format a numeric dollar amount cleanly."""
    if value is None or pd.isna(value):
        return "$0.00"
    return f"${value:,.2f}"


def format_percentage(value: float, decimals: int = 1) -> str:
    """Format a proportion (0-1) or percentage cleanly."""
    if value is None or pd.isna(value):
        return "0.0%"
    return f"{value * 100:.{decimals}f}%"


def categorize_risk(
    probability: float,
    low_threshold: float = config.DEFAULT_LOW_RISK_THRESHOLD,
    high_threshold: float = config.DEFAULT_HIGH_RISK_THRESHOLD,
) -> str:
    """Categorize a churn probability into Low, Medium, or High Risk.

    Default thresholds:
      - Low Risk: probability < 0.30
      - Medium Risk: 0.30 <= probability < 0.60
      - High Risk: probability >= 0.60
    """
    if low_threshold >= high_threshold:
        raise ValueError("low_threshold must be strictly less than high_threshold.")
    if probability < low_threshold:
        return "Low Risk"
    if probability < high_threshold:
        return "Medium Risk"
    return "High Risk"


def categorize_risk_series(
    probabilities: pd.Series | np.ndarray,
    low_threshold: float = config.DEFAULT_LOW_RISK_THRESHOLD,
    high_threshold: float = config.DEFAULT_HIGH_RISK_THRESHOLD,
) -> pd.Series:
    """Vectorized risk categorization for a series or array of probabilities."""
    if low_threshold >= high_threshold:
        raise ValueError("low_threshold must be strictly less than high_threshold.")
    probs = pd.Series(probabilities, dtype=float)
    conditions = [probs < low_threshold, probs < high_threshold]
    choices = ["Low Risk", "Medium Risk"]
    return pd.Series(np.select(conditions, choices, default="High Risk"), index=probs.index)


def estimate_revenue_at_risk(
    monthly_charges: pd.Series | np.ndarray | float,
    churn_probability: pd.Series | np.ndarray | float,
) -> pd.Series | float:
    """Estimate monthly revenue at risk as MonthlyCharges * ChurnProbability."""
    if isinstance(monthly_charges, (int, float)) and isinstance(churn_probability, (int, float)):
        return float(max(0.0, monthly_charges) * np.clip(churn_probability, 0.0, 1.0))
    charges = pd.Series(monthly_charges, dtype=float).clip(lower=0.0).fillna(0.0)
    probs = pd.Series(churn_probability, dtype=float).clip(0.0, 1.0).fillna(0.0)
    return (charges * probs).round(2)


def normalize_column_name(col: str) -> str:
    """Convert a column name into a canonical lowercase alphanumeric key for fuzzy matching."""
    return re.sub(r"[^a-z0-9]", "", str(col).strip().lower())


def map_column_names(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Map variant column names (case/underscore/space differences) to expected schema names."""
    expected_columns = [config.ID_COLUMN] + config.REQUIRED_FEATURE_COLUMNS + [config.TARGET_COLUMN]
    canonical_lookup = {normalize_column_name(col): col for col in expected_columns}

    aliases = {
        "custid": config.ID_COLUMN,
        "id": config.ID_COLUMN,
        "customer": config.ID_COLUMN,
        "tenuremonths": "tenure",
        "monthlycharge": "MonthlyCharges",
        "totalcharge": "TotalCharges",
        "churnlabel": config.TARGET_COLUMN,
        "churned": config.TARGET_COLUMN,
        "is_churn": config.TARGET_COLUMN,
        "ischurn": config.TARGET_COLUMN,
    }
    canonical_lookup.update(aliases)

    rename_map: dict[str, str] = {}
    used_targets: set[str] = set()
    for col in df.columns:
        norm = normalize_column_name(col)
        target = canonical_lookup.get(norm)
        if target and target not in used_targets:
            rename_map[col] = target
            used_targets.add(target)

    mapped_df = df.rename(columns=rename_map).copy()
    return mapped_df, rename_map


def save_json(data: Any, path: Path) -> None:
    """Persist a Python object as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)


def load_json(path: Path) -> Any:
    """Load JSON content from disk."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
