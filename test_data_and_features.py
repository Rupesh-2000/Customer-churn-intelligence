"""Tests for data loading, data cleaning, and feature engineering."""

from __future__ import annotations

from io import BytesIO

import pandas as pd
import pytest

from src.data_cleaning import clean_telco_data
from src.data_loader import DatasetLoadError, load_csv_safe, validate_and_standardize_df
from src.feature_engineering import TelcoFeatureEngineer, build_feature_and_preprocessing_pipeline


def test_load_csv_safe_missing_file(tmp_path):
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(DatasetLoadError):
        load_csv_safe(missing)


def test_clean_telco_data_handles_duplicates_and_blank_total_charges(sample_telco_df):
    duplicated_df = pd.concat([sample_telco_df, sample_telco_df.iloc[[0]]], ignore_index=True)
    cleaned, report = clean_telco_data(duplicated_df, include_target=True)

    assert report["duplicates_removed"] == 1
    assert report["final_rows"] == len(sample_telco_df)
    assert report["zero_tenure_total_charges_filled"] == 1
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert cleaned.loc[cleaned["customerID"] == "T-0004", "TotalCharges"].iloc[0] == 0.0
    assert set(cleaned["Churn"].unique()).issubset({0, 1})


def test_validate_and_standardize_variant_columns(sample_telco_df):
    variant_df = sample_telco_df.rename(
        columns={
            "customerID": "cust_id",
            "MonthlyCharges": "monthly_charges",
            "TotalCharges": "total charges",
            "InternetService": "internet_service",
        }
    )
    is_valid, errors, warnings, standardized = validate_and_standardize_df(
        variant_df, require_target=True
    )
    assert is_valid is True
    assert errors == []
    assert "customerID" in standardized.columns
    assert "MonthlyCharges" in standardized.columns
    assert "TotalCharges" in standardized.columns
    assert len(warnings) >= 1


def test_feature_engineering_drops_id_and_creates_domain_features(sample_telco_df):
    cleaned, _ = clean_telco_data(sample_telco_df, include_target=True)
    fe = TelcoFeatureEngineer()
    transformed = fe.fit_transform(cleaned)

    assert "customerID" not in transformed.columns
    assert "Churn" not in transformed.columns
    for expected in [
        "AvgMonthlySpend",
        "ChargeToAvgRatio",
        "NumActiveServices",
        "HasSecuritySupport",
        "IsAutoPay",
        "IsMonthToMonth",
        "TenureGroup",
    ]:
        assert expected in transformed.columns

    # Verify T-0006 has AutoPay=1 and IsMonthToMonth=0
    idx_6 = cleaned.index[cleaned["customerID"] == "T-0006"][0]
    assert transformed.loc[idx_6, "IsAutoPay"] == 1
    assert transformed.loc[idx_6, "IsMonthToMonth"] == 0


def test_preprocessing_pipeline_fit_transform(sample_telco_df):
    cleaned, _ = clean_telco_data(sample_telco_df, include_target=True)
    prep = build_feature_and_preprocessing_pipeline()
    X_mat = prep.fit_transform(cleaned)
    assert X_mat.shape[0] == len(cleaned)
    assert X_mat.shape[1] > 10


def test_csv_upload_rejects_missing_required_columns():
    bad_csv = BytesIO(b"customerID,gender,MonthlyCharges\n123,Female,50.0\n")
    df = load_csv_safe(bad_csv)
    is_valid, errors, _, _ = validate_and_standardize_df(df, require_target=False)
    assert is_valid is False
    assert any("Missing required feature columns" in e for e in errors)
