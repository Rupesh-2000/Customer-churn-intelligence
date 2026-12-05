"""End-to-end ML training, stratified validation, model comparison, and artifact persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

import config
from database.db import ingest_customer_data, save_predictions
from src.data_cleaning import clean_telco_data
from src.data_loader import load_raw_data
from src.eda import generate_eda_summary
from src.evaluation import METRIC_RATIONALE, evaluate_classifier, select_best_model
from src.feature_engineering import build_feature_and_preprocessing_pipeline
from utils.helpers import categorize_risk_series, estimate_revenue_at_risk, save_json

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


def build_candidate_models(scale_pos_weight: float) -> dict[str, Any]:
    """Construct reproducible classification estimators handling churn class imbalance."""
    candidates: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            max_iter=1500,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.85,
            random_state=config.RANDOM_STATE,
        ),
    }
    if XGBOOST_AVAILABLE:
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=config.RANDOM_STATE,
            n_jobs=-1,
        )
    return candidates


def run_training_pipeline(
    raw_data_path: Path | None = None,
    auto_download: bool = True,
    populate_db: bool = True,
) -> dict[str, Any]:
    """Execute the full training pipeline from raw CSV to saved model, reports, and SQLite DB."""
    raw_df, load_warnings = load_raw_data(
        filepath=raw_data_path, require_target=True, auto_download=auto_download
    )
    cleaned_df, cleaning_report = clean_telco_data(raw_df, include_target=True)
    cleaned_df.to_csv(config.PROCESSED_DATA_PATH, index=False)

    # Generate EDA artifacts on cleaned data
    eda_summary = generate_eda_summary(cleaned_df, save_reports=True)

    feature_cols = [c for c in config.REQUIRED_FEATURE_COLUMNS if c in cleaned_df.columns]
    X = cleaned_df[feature_cols].copy()
    y = cleaned_df[config.TARGET_COLUMN].astype(int).copy()
    customer_ids = cleaned_df[config.ID_COLUMN].copy()

    # Stratified split prevents target distribution shift and eliminates data leakage
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X,
        y,
        customer_ids,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = round(neg_count / pos_count, 3)

    candidates = build_candidate_models(scale_pos_weight=scale_pos_weight)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

    evaluations: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for model_name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessing", build_feature_and_preprocessing_pipeline()),
                ("classifier", estimator),
            ]
        )

        # Cross-validated ROC-AUC on training set only
        cv_roc_auc = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )

        # Fit strictly on training data
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        metrics = evaluate_classifier(
            y_true=y_test.to_numpy(),
            y_pred=y_pred,
            y_prob=y_prob,
            model_name=model_name,
        )
        metrics["cv_roc_auc_mean"] = round(float(cv_roc_auc.mean()), 4)
        metrics["cv_roc_auc_std"] = round(float(cv_roc_auc.std()), 4)

        evaluations.append(metrics)
        trained_pipelines[model_name] = pipeline

    best_metrics = select_best_model(evaluations)
    best_model_name = best_metrics["model_name"]
    best_pipeline = trained_pipelines[best_model_name]

    # Save best pipeline & metadata
    joblib.dump(best_pipeline, config.MODEL_ARTIFACT_PATH)

    # Save test predictions for evaluation / auditability
    test_probs = best_pipeline.predict_proba(X_test)[:, 1]
    test_preds = best_pipeline.predict(X_test)
    test_pred_df = pd.DataFrame(
        {
            config.ID_COLUMN: id_test.values,
            "actual_churn": y_test.values,
            "predicted_churn": test_preds,
            "churn_probability": test_probs.round(4),
            "risk_category": categorize_risk_series(test_probs).values,
            "MonthlyCharges": X_test["MonthlyCharges"].values,
            "estimated_revenue_at_risk": estimate_revenue_at_risk(
                X_test["MonthlyCharges"].values, test_probs
            ).values,
        }
    )
    test_pred_df.to_csv(config.TEST_PREDICTIONS_PATH, index=False)

    metadata = {
        "best_model_name": best_model_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": config.RANDOM_STATE,
        "test_size": config.TEST_SIZE,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "selection_criteria": "0.50 * ROC-AUC + 0.30 * Recall + 0.20 * F1-score",
        "best_model_metrics": {
            k: v
            for k, v in best_metrics.items()
            if k not in ("roc_curve", "classification_report")
        },
        "feature_columns": feature_cols,
        "cleaning_report": cleaning_report,
        "load_warnings": load_warnings,
        "metric_rationale": METRIC_RATIONALE,
        "xgboost_used": XGBOOST_AVAILABLE,
    }
    save_json(metadata, config.MODEL_METADATA_PATH)
    save_json(
        {
            "best_model": best_model_name,
            "selection_criteria": metadata["selection_criteria"],
            "metric_rationale": METRIC_RATIONALE,
            "models": evaluations,
        },
        config.MODEL_COMPARISON_PATH,
    )

    if populate_db:
        all_probs = best_pipeline.predict_proba(X)[:, 1]
        all_preds = best_pipeline.predict(X)
        full_pred_df = pd.DataFrame(
            {
                config.ID_COLUMN: cleaned_df[config.ID_COLUMN],
                "churn_probability": all_probs.round(4),
                "predicted_churn": all_preds,
                "risk_category": categorize_risk_series(all_probs),
                "estimated_revenue_at_risk": estimate_revenue_at_risk(
                    cleaned_df["MonthlyCharges"], all_probs
                ),
            }
        )
        ingest_customer_data(cleaned_df)
        save_predictions(full_pred_df, model_name=best_model_name)

    return {
        "best_model_name": best_model_name,
        "evaluations": evaluations,
        "metadata": metadata,
        "eda_overall": eda_summary["overall"],
    }


if __name__ == "__main__":
    results = run_training_pipeline(auto_download=True, populate_db=True)
    print(f"Training completed. Best model: {results['best_model_name']}")
    for m in results["evaluations"]:
        print(
            f"  - {m['model_name']}: ROC-AUC={m['roc_auc']:.4f}, "
            f"Recall={m['recall']:.4f}, Precision={m['precision']:.4f}, "
            f"F1={m['f1_score']:.4f}, Accuracy={m['accuracy']:.4f}"
        )
