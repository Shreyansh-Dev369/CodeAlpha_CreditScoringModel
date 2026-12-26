"""Binary classification evaluation metrics separated cleanly into prob vs hard-label."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def validate_probabilities(y_prob: Any, expected_len: int | None = None) -> np.ndarray[Any, Any]:
    """Validate 1D positive-class probability vector is finite and within [0, 1]."""
    probs = np.asarray(y_prob, dtype=np.float64)
    if probs.ndim != 1:
        raise ValueError(f"Expected 1D probability array, got shape {probs.shape}.")
    if expected_len is not None and probs.shape[0] != expected_len:
        raise ValueError(f"Probability length {probs.shape[0]} != expected {expected_len}.")
    if not np.all(np.isfinite(probs)):
        raise ValueError("Predicted probabilities contain NaN or infinite values.")
    if np.any(probs < -1e-12) or np.any(probs > 1.0 + 1e-12):
        raise ValueError(
            f"Predicted probabilities out of [0, 1]: min={probs.min():.6f}, max={probs.max():.6f}."
        )
    return np.asarray(np.clip(probs, 0.0, 1.0), dtype=np.float64)


def compute_classification_metrics(
    y_true: Any,
    y_prob: Any,
    *,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute required & supplemental binary metrics using positive class = 1.

    Probability-based metrics (``roc_auc``, ``pr_auc``, ``brier_score``) are computed
    strictly from continuous ``y_prob``. Hard-label metrics (``accuracy``, ``precision``,
    ``recall``, ``f1``, ``specificity``, ``balanced_accuracy``, ``mcc``, confusion matrix)
    use ``y_pred = (y_prob >= threshold).astype(int)``.
    """
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Threshold must lie in [0, 1], got {threshold}.")

    yt = np.asarray(y_true, dtype=np.int64)
    if yt.ndim != 1:
        raise ValueError(f"Expected 1D y_true array, got shape {yt.shape}.")
    if not set(np.unique(yt)).issubset({0, 1}):
        raise ValueError(f"Target must be binary {{0, 1}}, found {sorted(set(yt.tolist()))}.")

    probs = validate_probabilities(y_prob, expected_len=len(yt))
    y_pred = (probs >= threshold).astype(np.int64)

    cm = confusion_matrix(yt, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")

    has_both_classes = len(np.unique(yt)) == 2
    roc_auc: float | None = float(roc_auc_score(yt, probs)) if has_both_classes else None
    pr_auc: float | None = float(average_precision_score(yt, probs)) if has_both_classes else None
    brier = float(brier_score_loss(yt, probs))
    bal_acc = float(balanced_accuracy_score(yt, y_pred)) if has_both_classes else float("nan")
    mcc = (
        float(matthews_corrcoef(yt, y_pred))
        if len(np.unique(y_pred)) > 1 and has_both_classes
        else 0.0
    )

    return {
        "threshold": round(float(threshold), 4),
        "n_samples": int(len(yt)),
        "actual_positive_count": int(yt.sum()),
        "predicted_positive_count": int(y_pred.sum()),
        "predicted_positive_rate": round(float(y_pred.mean()), 6),
        "accuracy": round(float(accuracy_score(yt, y_pred)), 6),
        "precision": round(float(precision_score(yt, y_pred, pos_label=1, zero_division=0)), 6),
        "recall": round(float(recall_score(yt, y_pred, pos_label=1, zero_division=0)), 6),
        "f1": round(float(f1_score(yt, y_pred, pos_label=1, zero_division=0)), 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "specificity": round(specificity, 6) if np.isfinite(specificity) else None,
        "balanced_accuracy": round(bal_acc, 6) if np.isfinite(bal_acc) else None,
        "mcc": round(mcc, 6),
        "brier_score": round(brier, 6),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
