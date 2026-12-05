"""Leakage-free feature engineering and Scikit-learn preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

ENGINEERED_NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "AvgMonthlySpend",
    "ChargeToAvgRatio",
    "NumActiveServices",
    "HasSecuritySupport",
    "IsAutoPay",
    "IsMonthToMonth",
]

ENGINEERED_CATEGORICAL_FEATURES = config.CATEGORICAL_COLUMNS + ["TenureGroup"]


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-specific telecom churn features without using target or batch statistics."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "TelcoFeatureEngineer":
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        df = X.copy()

        # Remove identifier and target if accidentally passed
        for drop_col in [config.ID_COLUMN, config.TARGET_COLUMN]:
            if drop_col in df.columns:
                df = df.drop(columns=[drop_col])

        tenure = pd.to_numeric(df.get("tenure", 0), errors="coerce").fillna(0.0).clip(lower=0.0)
        monthly = pd.to_numeric(df.get("MonthlyCharges", 0), errors="coerce").fillna(0.0).clip(lower=0.0)
        total = pd.to_numeric(df.get("TotalCharges", np.nan), errors="coerce")

        # Average historical monthly spend
        avg_spend = np.where(
            (tenure > 0) & pd.notna(total),
            total / np.maximum(tenure, 1.0),
            monthly,
        )
        df["AvgMonthlySpend"] = np.round(avg_spend, 4)

        # Ratio of current monthly bill to historical average monthly spend
        df["ChargeToAvgRatio"] = np.where(
            df["AvgMonthlySpend"] > 0,
            monthly / df["AvgMonthlySpend"],
            1.0,
        )

        # Count active subscribed telecom services
        yes_service_cols = [
            "PhoneService",
            "MultipleLines",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]
        service_count = pd.Series(0, index=df.index, dtype=int)
        for col in yes_service_cols:
            if col in df.columns:
                service_count += (df[col].astype(str).str.strip().str.lower() == "yes").astype(int)
        if "InternetService" in df.columns:
            has_internet = ~df["InternetService"].astype(str).str.strip().str.lower().isin(["no", "nan", "none"])
            service_count += has_internet.astype(int)
        df["NumActiveServices"] = service_count

        # Security / tech support bundle flag
        online_sec = df.get("OnlineSecurity", pd.Series("No", index=df.index)).astype(str).str.lower() == "yes"
        tech_sup = df.get("TechSupport", pd.Series("No", index=df.index)).astype(str).str.lower() == "yes"
        df["HasSecuritySupport"] = (online_sec | tech_sup).astype(int)

        # Payment automation flag
        payment = df.get("PaymentMethod", pd.Series("", index=df.index)).astype(str).str.lower()
        df["IsAutoPay"] = payment.str.contains("automatic", na=False).astype(int)

        # Month-to-month contract indicator
        contract = df.get("Contract", pd.Series("", index=df.index)).astype(str).str.lower()
        df["IsMonthToMonth"] = (contract == "month-to-month").astype(int)

        # Tenure group bucket
        df["TenureGroup"] = pd.cut(
            tenure,
            bins=[-0.01, 12, 24, 48, np.inf],
            labels=["0-12m", "13-24m", "25-48m", "49m+"],
        ).astype(object)
        df["TenureGroup"] = df["TenureGroup"].fillna("0-12m")

        # Keep only defined feature columns in deterministic order
        expected_cols = ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES
        for col in expected_cols:
            if col not in df.columns:
                df[col] = np.nan

        return df[expected_cols]

    def get_feature_names_out(self, input_features=None):
        return np.array(ENGINEERED_NUMERIC_FEATURES + ENGINEERED_CATEGORICAL_FEATURES, dtype=object)


def build_preprocessor() -> ColumnTransformer:
    """Create a Scikit-learn ColumnTransformer for numeric scaling and categorical encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ENGINEERED_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, ENGINEERED_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_feature_and_preprocessing_pipeline() -> Pipeline:
    """Return full preprocessing pipeline combining feature engineering and ColumnTransformer."""
    return Pipeline(
        steps=[
            ("feature_engineering", TelcoFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
        ]
    )
