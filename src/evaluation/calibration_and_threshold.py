"""Probability calibration, threshold optimization, and bootstrap CI utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import compute_classification_metrics, validate_probabilities


def compute_expected_calibration_error(
    y_true: Any,
    y_prob: Any,
    *,
    n_bins: int = 10,
) -> float:
    """Compute quantile-binned Expected Calibration Error (weighted |acc - conf|)."""
    yt = np.asarray(y_true, dtype=np.int64)
    probs = validate_probabilities(y_prob, expected_len=len(yt))
    edges = np.unique(np.quantile(probs, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        return float(abs(yt.mean() - probs.mean()))

    ece = 0.0
    n = float(len(yt))
    for i in range(len(edges) - 1):
        low, high = edges[i], edges[i + 1]
        if i == len(edges) - 2:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(yt[mask].mean()) - float(probs[mask].mean()))
    return round(float(ece), 6)


def evaluate_calibration_candidates(
    base_fitted_pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    cv_n_splits: int = 5,
    random_state: int = 42,
    min_brier_improvement: float = 0.0005,
    max_auc_drop: float = 0.005,
) -> dict[str, Any]:
    """Compare uncalibrated vs train-CV Platt (sigmoid) and isotonic calibration on validation."""
    cv = StratifiedKFold(n_splits=cv_n_splits, shuffle=True, random_state=random_state)

    raw_val_prob = validate_probabilities(
        base_fitted_pipeline.predict_proba(X_val)[:, 1], expected_len=len(y_val)
    )
    estimators: dict[str, Any] = {"none_raw": base_fitted_pipeline}
    val_probs: dict[str, np.ndarray[Any, Any]] = {"none_raw": raw_val_prob}

    for method in ("sigmoid", "isotonic"):
        cal = CalibratedClassifierCV(
            estimator=clone(base_fitted_pipeline),
            method=method,
            cv=cv,
            n_jobs=1,
        )
        cal.fit(X_train, y_train)
        estimators[method] = cal
        val_probs[method] = validate_probabilities(
            cal.predict_proba(X_val)[:, 1], expected_len=len(y_val)
        )

    rows: list[dict[str, Any]] = []
    curves: dict[str, dict[str, list[float]]] = {}
    y_val_arr = np.asarray(y_val, dtype=np.int64)
    base_rate = float(y_val_arr.mean())

    for name, probs in val_probs.items():
        brier = float(brier_score_loss(y_val_arr, probs))
        ll = float(log_loss(y_val_arr, np.clip(probs, 1e-12, 1.0 - 1e-12), labels=[0, 1]))
        ece = compute_expected_calibration_error(y_val_arr, probs, n_bins=10)
        roc = float(roc_auc_score(y_val_arr, probs))
        pr = float(average_precision_score(y_val_arr, probs))
        frac_pos, mean_pred = calibration_curve(y_val_arr, probs, n_bins=10, strategy="quantile")
        curves[name] = {
            "mean_pred": [round(float(v), 6) for v in mean_pred],
            "frac_pos": [round(float(v), 6) for v in frac_pos],
        }
        rows.append(
            {
                "calibration_method": name,
                "val_base_rate": round(base_rate, 6),
                "mean_predicted_prob": round(float(probs.mean()), 6),
                "brier_score": round(brier, 6),
                "log_loss": round(ll, 6),
                "ece_10_quantile": round(ece, 6),
                "roc_auc": round(roc, 6),
                "pr_auc": round(pr, 6),
            }
        )

    comp_df = pd.DataFrame(rows)
    raw_row = comp_df.loc[comp_df["calibration_method"] == "none_raw"].iloc[0]
    raw_brier = float(raw_row["brier_score"])
    raw_auc = float(raw_row["roc_auc"])

    # Prefer calibrated model ONLY if it meaningfully improves Brier without harming ROC-AUC.
    chosen_method = "none_raw"
    best_brier = raw_brier
    for _, rec in comp_df.iterrows():
        m_name = str(rec["calibration_method"])
        if m_name == "none_raw":
            continue
        brier_gain = raw_brier - float(rec["brier_score"])
        auc_drop = raw_auc - float(rec["roc_auc"])
        if (
            brier_gain >= min_brier_improvement
            and auc_drop <= max_auc_drop
            and float(rec["brier_score"]) < best_brier
        ):
            chosen_method = m_name
            best_brier = float(rec["brier_score"])

    if chosen_method == "none_raw":
        rationale = (
            f"Retained uncalibrated model ('none_raw', Brier={raw_brier:.6f}): neither sigmoid "
            f"nor isotonic achieved >= {min_brier_improvement:.4f} Brier improvement on validation "
            f"while keeping ROC-AUC drop <= {max_auc_drop:.4f}. Avoids extra wrapper complexity."
        )
    else:
        chosen_row = comp_df.loc[comp_df["calibration_method"] == chosen_method].iloc[0]
        rationale = (
            f"Selected '{chosen_method}' calibration (5-fold train-only CV): validation Brier "
            f"improved {raw_brier:.6f} -> {float(chosen_row['brier_score']):.6f} "
            f"(Δ={float(chosen_row['brier_score']) - raw_brier:+.6f}), ECE "
            f"{float(raw_row['ece_10_quantile']):.6f} -> "
            f"{float(chosen_row['ece_10_quantile']):.6f}, ROC-AUC "
            f"{raw_auc:.6f} -> {float(chosen_row['roc_auc']):.6f}."
        )

    return {
        "chosen_method": chosen_method,
        "chosen_estimator": estimators[chosen_method],
        "chosen_val_probs": val_probs[chosen_method],
        "all_val_probs": val_probs,
        "comparison_table": comp_df,
        "reliability_curves": curves,
        "rationale": rationale,
    }


def sweep_thresholds(
    y_true: Any,
    y_prob: Any,
    *,
    thresholds: np.ndarray[Any, Any] | None = None,
) -> pd.DataFrame:
    """Evaluate classification metrics & hypothetical cost ratios across thresholds."""
    yt = np.asarray(y_true, dtype=np.int64)
    probs = validate_probabilities(y_prob, expected_len=len(yt))
    grid = (
        np.round(np.arange(0.05, 0.951, 0.01), 2)
        if thresholds is None
        else np.asarray(thresholds, dtype=np.float64)
    )

    rows: list[dict[str, Any]] = []
    for thr in grid:
        t = float(thr)
        m = compute_classification_metrics(yt, probs, threshold=t)
        y_pred = (probs >= t).astype(np.int64)
        f2 = float(fbeta_score(yt, y_pred, beta=2.0, pos_label=1, zero_division=0))
        tn, fp, fn, tp = int(m["tn"]), int(m["fp"]), int(m["fn"]), int(m["tp"])
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else float("nan")
        n = float(len(yt))
        rows.append(
            {
                "threshold": round(t, 4),
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "f2": round(f2, 6),
                "specificity": m["specificity"],
                "balanced_accuracy": m["balanced_accuracy"],
                "mcc": m["mcc"],
                "fpr": round(fpr, 6),
                "fnr": round(fnr, 6),
                "predicted_positive_count": m["predicted_positive_count"],
                "predicted_positive_rate": m["predicted_positive_rate"],
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                # Hypothetical illustrative unit costs (NOT real bank economics)
                "hyp_cost_fn2_fp1_per_1k": round(((2.0 * fn + fp) / n) * 1000.0, 2),
                "hyp_cost_fn3_fp1_per_1k": round(((3.0 * fn + fp) / n) * 1000.0, 2),
                "hyp_cost_fn5_fp1_per_1k": round(((5.0 * fn + fp) / n) * 1000.0, 2),
            }
        )
    return pd.DataFrame(rows)


def select_threshold_scenarios(sweep_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Return primary F1-optimal threshold plus reference & hypothetical sensitivity rows."""

    def _pick_max(col: str) -> dict[str, Any]:
        # Deterministic tie-break: higher col, higher recall, closer to 0.50
        ranked = sweep_df.assign(_dist=(sweep_df["threshold"] - 0.50).abs()).sort_values(
            by=[col, "recall", "_dist"], ascending=[False, False, True]
        )
        return {
            k: (v.item() if hasattr(v, "item") else v)
            for k, v in ranked.iloc[0].items()
            if k != "_dist"
        }

    def _pick_min(col: str) -> dict[str, Any]:
        ranked = sweep_df.assign(_dist=(sweep_df["threshold"] - 0.50).abs()).sort_values(
            by=[col, "recall", "_dist"], ascending=[True, False, True]
        )
        return {
            k: (v.item() if hasattr(v, "item") else v)
            for k, v in ranked.iloc[0].items()
            if k != "_dist"
        }

    ref_row = sweep_df.loc[(sweep_df["threshold"] - 0.50).abs().idxmin()]
    ref_dict = {k: (v.item() if hasattr(v, "item") else v) for k, v in ref_row.items()}

    return {
        "reference_0_50": ref_dict,
        "max_f1_primary": _pick_max("f1"),
        "max_f2_recall_emphasis": _pick_max("f2"),
        "max_balanced_accuracy": _pick_max("balanced_accuracy"),
        "hyp_cost_fn2_fp1": _pick_min("hyp_cost_fn2_fp1_per_1k"),
        "hyp_cost_fn3_fp1": _pick_min("hyp_cost_fn3_fp1_per_1k"),
        "hyp_cost_fn5_fp1": _pick_min("hyp_cost_fn5_fp1_per_1k"),
    }


def compute_stratified_bootstrap_cis(
    y_true: Any,
    y_prob: Any,
    *,
    threshold: float,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute stratified percentile bootstrap CIs strictly for test uncertainty reporting."""
    yt = np.asarray(y_true, dtype=np.int64)
    probs = validate_probabilities(y_prob, expected_len=len(yt))
    idx_neg = np.flatnonzero(yt == 0)
    idx_pos = np.flatnonzero(yt == 1)
    if len(idx_neg) == 0 or len(idx_pos) == 0:
        raise ValueError("Stratified bootstrap requires both class 0 and class 1 observations.")

    rng = np.random.default_rng(random_state)
    metric_keys = (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "specificity",
        "balanced_accuracy",
        "mcc",
        "brier_score",
    )
    samples: dict[str, list[float]] = {k: [] for k in metric_keys}

    for _ in range(n_bootstrap):
        b_neg = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        b_pos = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        b_idx = np.concatenate([b_neg, b_pos])
        m = compute_classification_metrics(yt[b_idx], probs[b_idx], threshold=threshold)
        for k in metric_keys:
            val = m[k]
            if val is not None and np.isfinite(val):
                samples[k].append(float(val))

    alpha = (1.0 - ci_level) / 2.0
    low_q = alpha * 100.0
    high_q = (1.0 - alpha) * 100.0
    return {
        k: {
            "ci_low": round(float(np.percentile(v, low_q)), 6),
            "ci_high": round(float(np.percentile(v, high_q)), 6),
        }
        for k, v in samples.items()
        if v
    }
