"""Binary classification metrics and validation-only threshold selection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, object]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    has_both_classes = len(np.unique(y_true_arr)) == 2
    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else None
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).tolist()

    return {
        "threshold": round(float(threshold), 4),
        "n_samples": int(len(y_true_arr)),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": cm,
    }


def tune_threshold_on_validation(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select the decision threshold maximizing F1 on validation probabilities ONLY."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.10, 0.90, 81):
        preds = (y_prob_arr >= thr).astype(int)
        score = float(f1_score(y_true_arr, preds, zero_division=0))
        if score > best_f1 or (np.isclose(score, best_f1) and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 4)

