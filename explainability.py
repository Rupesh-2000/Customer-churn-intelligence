"""Model explainability using SHAP with deterministic feature-importance fallbacks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

import config

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


def _extract_feature_names(pipeline: Any) -> list[str]:
    """Retrieve transformed feature names from the preprocessing pipeline."""
    prep = pipeline.named_steps["preprocessing"]
    col_transformer = prep.named_steps["preprocessor"]
    try:
        names = col_transformer.get_feature_names_out()
        return [str(n) for n in names]
    except Exception:
        # Fallback to numeric count
        return [f"feature_{i}" for i in range(100)]


def _transform_features(pipeline: Any, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Transform raw DataFrame using the fitted preprocessing steps of the pipeline."""
    feature_cols = [c for c in config.REQUIRED_FEATURE_COLUMNS if c in X.columns]
    prep = pipeline.named_steps["preprocessing"]
    X_trans = prep.transform(X[feature_cols])
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    feature_names = _extract_feature_names(pipeline)
    if len(feature_names) != X_trans.shape[1]:
        feature_names = [f"feature_{i}" for i in range(X_trans.shape[1])]
    return np.asarray(X_trans, dtype=float), feature_names


def _extract_positive_shap_values(shap_vals: Any) -> np.ndarray:
    """Normalize SHAP output shapes across binary tree/linear/kernel explainers."""
    if isinstance(shap_vals, list):
        # Binary classifier list: index 1 is positive churn class
        arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0], dtype=float)
    elif hasattr(shap_vals, "values"):
        arr = np.asarray(shap_vals.values, dtype=float)
    else:
        arr = np.asarray(shap_vals, dtype=float)

    if arr.ndim == 3 and arr.shape[-1] == 2:
        arr = arr[:, :, 1]
    return arr


def _compute_shap_matrix(
    classifier: Any, X_trans: np.ndarray, background: np.ndarray
) -> tuple[np.ndarray, float, str]:
    """Compute SHAP values and expected base value for supported Scikit-learn/XGBoost estimators."""
    if not SHAP_AVAILABLE:
        raise RuntimeError("SHAP library is unavailable.")

    cls_name = classifier.__class__.__name__.lower()
    if "forest" in cls_name or "gradientboosting" in cls_name or "xgb" in cls_name:
        explainer = shap.TreeExplainer(classifier)
        raw_vals = explainer.shap_values(X_trans)
        shap_matrix = _extract_positive_shap_values(raw_vals)
        exp_val = explainer.expected_value
        if isinstance(exp_val, (list, np.ndarray)):
            base_val = float(exp_val[1] if len(exp_val) > 1 else exp_val[0])
        else:
            base_val = float(exp_val)
        return shap_matrix, base_val, "SHAP TreeExplainer"

    if "logistic" in cls_name:
        explainer = shap.LinearExplainer(classifier, background)
        raw_vals = explainer.shap_values(X_trans)
        shap_matrix = _extract_positive_shap_values(raw_vals)
        exp_val = explainer.expected_value
        base_val = float(exp_val[0] if isinstance(exp_val, (list, np.ndarray)) else exp_val)
        return shap_matrix, base_val, "SHAP LinearExplainer"

    explainer = shap.Explainer(classifier.predict_proba, background)
    explanation = explainer(X_trans)
    shap_matrix = _extract_positive_shap_values(explanation)
    base_val = float(np.mean(explanation.base_values))
    return shap_matrix, base_val, "SHAP Explainer"


def get_global_feature_importance(
    pipeline: Any,
    X_sample: pd.DataFrame,
    y_sample: pd.Series | None = None,
    top_n: int = 15,
    max_shap_rows: int = 300,
) -> tuple[pd.DataFrame, str]:
    """Compute global feature importance via SHAP, with intrinsic/permutation fallback."""
    sample_df = X_sample.head(max_shap_rows).copy()
    X_trans, feature_names = _transform_features(pipeline, sample_df)
    classifier = pipeline.named_steps["classifier"]

    if SHAP_AVAILABLE and len(X_trans) > 0:
        try:
            background = X_trans[: min(100, len(X_trans))]
            shap_matrix, _, method = _compute_shap_matrix(classifier, X_trans, background)
            mean_abs = np.mean(np.abs(shap_matrix), axis=0)
            imp_df = (
                pd.DataFrame({"Feature": feature_names, "Importance": mean_abs})
                .sort_values("Importance", ascending=False)
                .head(top_n)
                .reset_index(drop=True)
            )
            return imp_df, f"{method} (Mean |SHAP Value|)"
        except Exception:
            pass

    # Reliable fallback 1: Permutation importance when y_sample is provided
    if y_sample is not None and len(sample_df) >= 20:
        try:
            feature_cols = [c for c in config.REQUIRED_FEATURE_COLUMNS if c in sample_df.columns]
            perm = permutation_importance(
                pipeline,
                sample_df[feature_cols],
                y_sample.loc[sample_df.index],
                n_repeats=5,
                random_state=config.RANDOM_STATE,
                scoring="roc_auc",
            )
            imp_df = (
                pd.DataFrame({"Feature": feature_cols, "Importance": perm.importances_mean})
                .sort_values("Importance", ascending=False)
                .head(top_n)
                .reset_index(drop=True)
            )
            return imp_df, "Permutation Importance (ROC-AUC Drop)"
        except Exception:
            pass

    # Reliable fallback 2: Intrinsic tree feature_importances_ or linear |coef_|
    if hasattr(classifier, "feature_importances_"):
        importances = np.asarray(classifier.feature_importances_, dtype=float)
        method = "Model Intrinsic Feature Importance"
    elif hasattr(classifier, "coef_"):
        importances = np.abs(np.asarray(classifier.coef_[0], dtype=float))
        method = "Logistic Regression |Coefficient|"
    else:
        importances = np.zeros(len(feature_names), dtype=float)
        method = "Unavailable"

    imp_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return imp_df, method


def explain_individual_customer(
    pipeline: Any,
    customer_df: pd.DataFrame,
    background_df: pd.DataFrame | None = None,
    top_n: int = 10,
) -> dict[str, Any]:
    """Explain an individual customer's churn prediction using SHAP or linear/tree attribution."""
    if customer_df.empty:
        raise ValueError("Customer DataFrame must contain at least one row.")

    single_row = customer_df.iloc[[0]].copy()
    feature_cols = [c for c in config.REQUIRED_FEATURE_COLUMNS if c in single_row.columns]
    pred_prob = float(pipeline.predict_proba(single_row[feature_cols])[:, 1][0])

    X_trans, feature_names = _transform_features(pipeline, single_row)
    classifier = pipeline.named_steps["classifier"]

    if background_df is not None and not background_df.empty:
        bg_trans, _ = _transform_features(pipeline, background_df.head(100))
    else:
        bg_trans = X_trans

    contributions: np.ndarray | None = None
    method = ""
    base_value = pred_prob

    if SHAP_AVAILABLE:
        try:
            shap_mat, base_value, method = _compute_shap_matrix(classifier, X_trans, bg_trans)
            contributions = shap_mat[0]
        except Exception:
            contributions = None

    if contributions is None:
        # Honest fallback for linear or tree models using standardized deviation * weight
        if hasattr(classifier, "coef_"):
            coefs = np.asarray(classifier.coef_[0], dtype=float)
            contributions = X_trans[0] * coefs
            base_value = float(classifier.intercept_[0]) if hasattr(classifier, "intercept_") else 0.0
            method = "Linear Feature Contribution (Fallback)"
        elif hasattr(classifier, "feature_importances_"):
            # Show active feature importance weighted by presence/deviation from background mean
            bg_mean = np.mean(bg_trans, axis=0) if len(bg_trans) > 0 else np.zeros_like(X_trans[0])
            imp = np.asarray(classifier.feature_importances_, dtype=float)
            contributions = (X_trans[0] - bg_mean) * imp
            method = "Feature Deviation x Importance (Fallback)"
        else:
            contributions = np.zeros(len(feature_names), dtype=float)
            method = "Fallback Attribution"

    # Keep only active or impactful encoded features
    rows = []
    for fname, val, contrib in zip(feature_names, X_trans[0], contributions):
        # Skip one-hot features that are 0 unless they have noticeable negative SHAP impact
        if abs(contrib) < 1e-5 and val == 0:
            continue
        rows.append(
            {
                "Feature": fname,
                "TransformedValue": round(float(val), 3),
                "Impact": round(float(contrib), 4),
                "AbsImpact": abs(float(contrib)),
                "Direction": "Increases Churn Risk" if contrib > 0 else "Decreases Churn Risk",
            }
        )

    contrib_df = (
        pd.DataFrame(rows)
        .sort_values("AbsImpact", ascending=False)
        .head(top_n)
        .drop(columns=["AbsImpact"])
        .reset_index(drop=True)
    )

    return {
        "predicted_probability": round(pred_prob, 4),
        "base_value": round(float(base_value), 4),
        "method": method,
        "contributions": contrib_df,
    }
