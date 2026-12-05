"""Model evaluation metrics, ROC curves, and business-aligned model selection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

METRIC_RATIONALE = {
    "Recall": (
        "Measures the share of actual churners correctly flagged. High recall minimizes "
        "missed at-risk customers (False Negatives), which is critical because losing a "
        "customer costs substantially more than offering a retention incentive."
    ),
    "Precision": (
        "Measures the share of flagged customers who would actually churn. Higher precision "
        "prevents wasting retention budgets and agent outreach on loyal customers (False Positives)."
    ),
    "ROC-AUC": (
        "Evaluates ranking quality across all probability thresholds independently of class "
        "imbalance, ensuring churn risk scores meaningfully separate high-risk from low-risk accounts."
    ),
    "Accuracy": (
        "Alone can be misleading on imbalanced churn datasets (~73% retained vs ~27% churned), "
        "because predicting 'No Churn' for everyone still yields ~73% accuracy with 0% recall."
    ),
}


def evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """Compute comprehensive binary classification metrics and ROC curve coordinates."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    cm = confusion_matrix(y_true, y_pred).tolist()
    cls_report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)

    # Business-aligned selection score: prioritizes probability ranking (ROC-AUC) and churn capture (Recall & F1)
    selection_score = 0.50 * roc_auc + 0.30 * rec + 0.20 * f1

    return {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "selection_score": round(float(selection_score), 4),
        "confusion_matrix": cm,
        "classification_report": cls_report,
        "roc_curve": {
            "fpr": [round(float(x), 5) for x in fpr],
            "tpr": [round(float(x), 5) for x in tpr],
        },
    }


def select_best_model(evaluation_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the top-performing model using ROC-AUC, Recall, and F1 (never Accuracy alone)."""
    if not evaluation_results:
        raise ValueError("Cannot select best model from an empty evaluation list.")
    ranked = sorted(
        evaluation_results,
        key=lambda m: (m["selection_score"], m["roc_auc"], m["recall"]),
        reverse=True,
    )
    return ranked[0]
