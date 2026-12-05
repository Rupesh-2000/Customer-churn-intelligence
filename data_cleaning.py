"""Data cleaning and normalization functions without target or train-test leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def clean_telco_data(
    df: pd.DataFrame,
    include_target: bool = True,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean raw Telco customer churn data deterministically.

    Performs row-level cleaning only (no global dataset statistics such as medians or modes
    that could leak test distribution information into training). Statistical imputation is
    performed inside the Scikit-learn preprocessing pipeline fit on the training split only.

    Returns:
        (cleaned_df, cleaning_report)
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Trim whitespace in all object/string columns and convert blank strings to NaN
    object_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        cleaned[col] = cleaned[col].astype("string").str.strip()
        cleaned[col] = cleaned[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NULL": pd.NA})

    # Ensure customerID exists and deduplicate
    duplicates_removed = 0
    if drop_duplicates:
        before_dedup = len(cleaned)
        cleaned = cleaned.drop_duplicates()
        if config.ID_COLUMN in cleaned.columns:
            cleaned = cleaned.drop_duplicates(subset=[config.ID_COLUMN], keep="first")
        duplicates_removed = before_dedup - len(cleaned)

    # Normalize SeniorCitizen to binary 0 / 1 numeric
    if "SeniorCitizen" in cleaned.columns:
        senior_map = {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}
        if cleaned["SeniorCitizen"].dtype == object or str(cleaned["SeniorCitizen"].dtype) == "string":
            cleaned["SeniorCitizen"] = (
                cleaned["SeniorCitizen"].astype(str).str.strip().str.lower().map(senior_map)
            )
        cleaned["SeniorCitizen"] = pd.to_numeric(cleaned["SeniorCitizen"], errors="coerce")

    # Convert numerical columns safely (TotalCharges often contains blank strings in IBM dataset)
    for num_col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        if num_col in cleaned.columns:
            cleaned[num_col] = pd.to_numeric(cleaned[num_col], errors="coerce")

    # Enforce physical bounds on tenure and charges
    if "tenure" in cleaned.columns:
        cleaned.loc[cleaned["tenure"] < 0, "tenure"] = np.nan
    if "MonthlyCharges" in cleaned.columns:
        cleaned.loc[cleaned["MonthlyCharges"] < 0, "MonthlyCharges"] = np.nan
    if "TotalCharges" in cleaned.columns:
        cleaned.loc[cleaned["TotalCharges"] < 0, "TotalCharges"] = np.nan

    # Deterministic rule for zero-tenure customers whose TotalCharges is blank in IBM dataset
    blank_total_charges_fixed = 0
    if {"tenure", "TotalCharges"}.issubset(cleaned.columns):
        zero_tenure_mask = (cleaned["tenure"] == 0) & (cleaned["TotalCharges"].isna())
        blank_total_charges_fixed = int(zero_tenure_mask.sum())
        cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    # Standardize categorical string values safely (preserve NaN for pipeline imputer)
    yes_no_cols = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
    for col in yes_no_cols:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace({"1": "Yes", "0": "No", "true": "Yes", "false": "No"})

    # Convert object/string columns back to standard object/float for scikit-learn compatibility
    for col in cleaned.columns:
        if str(cleaned[col].dtype) == "string":
            cleaned[col] = cleaned[col].astype(object)
            cleaned[col] = cleaned[col].where(pd.notna(cleaned[col]), np.nan)

    # Standardize target column if present and requested
    if include_target and config.TARGET_COLUMN in cleaned.columns:
        target_map = {
            "yes": 1,
            "no": 0,
            "1": 1,
            "0": 0,
            "true": 1,
            "false": 0,
            "churn": 1,
            "no churn": 0,
            "retained": 0,
        }
        if not pd.api.types.is_numeric_dtype(cleaned[config.TARGET_COLUMN]):
            cleaned[config.TARGET_COLUMN] = (
                cleaned[config.TARGET_COLUMN].astype(str).str.strip().str.lower().map(target_map)
            )
        cleaned[config.TARGET_COLUMN] = pd.to_numeric(cleaned[config.TARGET_COLUMN], errors="coerce")
        cleaned = cleaned.dropna(subset=[config.TARGET_COLUMN]).copy()
        cleaned[config.TARGET_COLUMN] = cleaned[config.TARGET_COLUMN].astype(int)

    cleaned = cleaned.reset_index(drop=True)

    report = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(cleaned)),
        "duplicates_removed": int(duplicates_removed),
        "zero_tenure_total_charges_filled": blank_total_charges_fixed,
        "remaining_missing_values": int(cleaned.isna().sum().sum()),
    }
    return cleaned, report
