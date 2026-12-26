"""Global and local explainability for the frozen Phase 07 RandomForest pipeline.

Notes on SHAP availability:
    The optional `shap` package is not installed in this environment (and drive C: has
    0 GB free, so we do not mutate the frozen runtime environment). Instead, we implement:
      1. Permutation Feature Importance on held-out validation data (PR-AUC & ROC-AUC).
      2. Grouped Permutation Feature Importance across correlated feature families.
      3. Model-specific impurity importance (entropy MDI) for comparison caveats.
      4. Exact pure-NumPy Saabas tree-path decomposition across all 300 trees, verified
         mathematically so base_value + sum(contributions) == predict_proba(X)[:, 1].
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.config import PROJECT_ROOT, TARGET_COLUMN
from src.evaluation.metrics import validate_probabilities
from src.features.feature_definitions import (
    ALL_MODEL_FEATURE_COLUMNS,
    FORBIDDEN_MODEL_COLUMNS,
)
from src.features.feature_validation import validate_feature_matrix

FINAL_MODELS_DIR = PROJECT_ROOT / "models" / "final"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "phase_04"

# Logical correlated feature families for grouped permutation importance
FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "repayment_status_raw": ("PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"),
    "repayment_engineered": (
        "num_delayed_months",
        "num_severe_delay_months",
        "max_pay_delay",
        "recent_delay_flag",
    ),
    "bill_amounts_raw": (
        "BILL_AMT1",
        "BILL_AMT2",
        "BILL_AMT3",
        "BILL_AMT4",
        "BILL_AMT5",
        "BILL_AMT6",
    ),
    "bill_engineered": (
        "avg_bill_amt",
        "max_bill_amt",
        "min_bill_amt",
        "bill_amt_range",
        "all_zero_bill_flag",
        "negative_bill_months",
    ),
    "pay_amounts_raw": (
        "PAY_AMT1",
        "PAY_AMT2",
        "PAY_AMT3",
        "PAY_AMT4",
        "PAY_AMT5",
        "PAY_AMT6",
    ),
    "pay_engineered": (
        "avg_pay_amt",
        "max_pay_amt",
        "pay_amt_std",
        "num_zero_pay_months",
        "all_zero_pay_flag",
    ),
    "limit_and_utilization": (
        "LIMIT_BAL",
        "utilization_m1",
        "avg_utilization",
        "over_limit_months",
    ),
    "trends_and_pay_ratios": (
        "lagged_pay_to_bill_mean",
        "total_pay_to_bill_ratio",
        "bill_amt_mom_change_latest",
        "bill_amt_trend_apr_to_sep",
        "pay_amt_mom_change_latest",
        "pay_amt_trend_apr_to_sep",
    ),
}


def sha256_file(path: Path) -> str:
    """Compute uppercase SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_and_verify_frozen_bundle(
    final_dir: Path = FINAL_MODELS_DIR,
) -> tuple[Pipeline, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load the frozen Phase 07 pipeline and verify SHA-256 and config integrity."""
    config_path = final_dir / "final_model_config.json"
    meta_path = final_dir / "final_model_metadata.json"
    schema_path = final_dir / "final_feature_schema.json"

    final_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if final_cfg.get("frozen") is not True:
        raise RuntimeError("Final model config must have frozen=True.")

    model_path = final_dir / str(final_cfg["artifact_filename"])
    actual_sha = sha256_file(model_path)
    expected_sha = str(final_cfg["artifact_sha256"]).upper()
    if actual_sha != expected_sha:
        raise ValueError(
            f"Frozen artifact SHA-256 mismatch: expected {expected_sha}, got {actual_sha}."
        )

    pipeline: Pipeline = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    # Confirm zero forbidden demographic/ID/target features enter the schema
    forbidden_overlap = set(schema["feature_names_ordered"]) & set(FORBIDDEN_MODEL_COLUMNS)
    if forbidden_overlap:
        raise ValueError(f"Forbidden columns present in frozen schema: {sorted(forbidden_overlap)}")
    return pipeline, final_cfg, meta, schema


def extract_canonical_feature_names(pipeline: Pipeline) -> list[str]:
    """Return canonical feature names matching the classifier column order."""
    preprocessor = pipeline.named_steps["preprocessor"]
    raw_out = list(preprocessor.get_feature_names_out())
    cleaned = [name.split("__", 1)[-1] for name in raw_out]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("Duplicate canonical feature names after stripping transformer prefixes.")
    forbidden_overlap = set(cleaned) & set(FORBIDDEN_MODEL_COLUMNS)
    if forbidden_overlap:
        bad = sorted(forbidden_overlap)
        raise ValueError(f"Forbidden columns found inside preprocessor: {bad}")
    return cleaned


def compute_saabas_contributions(
    pipeline: Pipeline,
    X: pd.DataFrame,
    *,
    positive_class_index: int = 1,
) -> tuple[float, pd.DataFrame, float]:
    """Compute exact Saabas tree-path contributions for a RandomForest pipeline.

    Returns:
        base_value: Mean root-node positive-class probability across all trees.
        contributions: DataFrame of shape (n_samples, n_features) in canonical feature order.
        max_additivity_error: max |base_value + sum(contrib) - predict_proba(X)[:, pos_idx]|.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    if not hasattr(clf, "estimators_"):
        raise TypeError(f"Expected tree ensemble with estimators_, got {type(clf).__name__}.")

    feature_names = extract_canonical_feature_names(pipeline)
    X_trans = np.asarray(preprocessor.transform(X), dtype=np.float64)
    n_samples, n_features = X_trans.shape
    if n_features != len(feature_names):
        raise ValueError(f"Transformed column count {n_features} != {len(feature_names)} names.")

    n_trees = len(clf.estimators_)
    total_contrib = np.zeros((n_samples, n_features), dtype=np.float64)
    root_sum = 0.0

    for estimator in clf.estimators_:
        tree = estimator.tree_
        values = tree.value[:, 0, :]
        denom = np.maximum(values.sum(axis=1), 1e-12)
        node_prob = values[:, positive_class_index] / denom
        root_sum += float(node_prob[0])

        node_indicator = tree.decision_path(X_trans.astype(np.float32))
        indptr = node_indicator.indptr
        indices = node_indicator.indices
        feat_arr = tree.feature

        for i in range(n_samples):
            path = indices[indptr[i] : indptr[i + 1]]
            if len(path) <= 1:
                continue
            parent_nodes = path[:-1]
            child_nodes = path[1:]
            deltas = node_prob[child_nodes] - node_prob[parent_nodes]
            feats = feat_arr[parent_nodes]
            for f_idx, delta in zip(feats, deltas, strict=True):
                total_contrib[i, int(f_idx)] += float(delta)

    base_value = root_sum / n_trees
    mean_contrib = total_contrib / n_trees

    probs = validate_probabilities(
        pipeline.predict_proba(X)[:, positive_class_index], expected_len=n_samples
    )
    reconstructed = base_value + mean_contrib.sum(axis=1)
    max_err = float(np.max(np.abs(reconstructed - probs)))
    contrib_df = pd.DataFrame(mean_contrib, columns=feature_names, index=X.index)
    return base_value, contrib_df, max_err


def compute_global_importances(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    contrib_df: pd.DataFrame,
    *,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation (PR-AUC & ROC-AUC), entropy MDI, and Saabas global summaries."""
    feature_names_input = list(X_eval.columns)
    canonical_clf_names = extract_canonical_feature_names(pipeline)
    clf = pipeline.named_steps["classifier"]

    if set(feature_names_input) != set(canonical_clf_names):
        raise ValueError("Input feature set does not match classifier transformed feature set.")

    perm = permutation_importance(
        pipeline,
        X_eval,
        y_eval,
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )

    mdi_map = dict(zip(canonical_clf_names, clf.feature_importances_, strict=True))
    mean_abs_saabas = contrib_df.abs().mean(axis=0).to_dict()
    mean_signed_saabas = contrib_df.mean(axis=0).to_dict()
    std_saabas = contrib_df.std(axis=0).to_dict()

    # Map feature to logical family
    group_lookup: dict[str, str] = {}
    for gname, cols in FEATURE_GROUPS.items():
        for col in cols:
            group_lookup[col] = gname

    rows: list[dict[str, Any]] = []
    for idx, feat in enumerate(feature_names_input):
        rows.append(
            {
                "feature": feat,
                "feature_group": group_lookup.get(feat, "other"),
                "perm_pr_auc_mean": round(float(perm["pr_auc"].importances_mean[idx]), 6),
                "perm_pr_auc_std": round(float(perm["pr_auc"].importances_std[idx]), 6),
                "perm_roc_auc_mean": round(float(perm["roc_auc"].importances_mean[idx]), 6),
                "perm_roc_auc_std": round(float(perm["roc_auc"].importances_std[idx]), 6),
                "mdi_impurity_importance": round(float(mdi_map[feat]), 6),
                "saabas_mean_abs_contrib": round(float(mean_abs_saabas[feat]), 6),
                "saabas_mean_signed_contrib": round(float(mean_signed_saabas[feat]), 6),
                "saabas_std_contrib": round(float(std_saabas[feat]), 6),
            }
        )

    df = pd.DataFrame(rows).sort_values("perm_pr_auc_mean", ascending=False).reset_index(drop=True)
    df["perm_pr_auc_rank"] = np.arange(1, len(df) + 1)
    df["mdi_rank"] = df["mdi_impurity_importance"].rank(ascending=False, method="min").astype(int)
    df["saabas_rank"] = (
        df["saabas_mean_abs_contrib"].rank(ascending=False, method="min").astype(int)
    )
    return df


def compute_grouped_permutation_importance(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    *,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Permute correlated feature families jointly to quantify group-level drop in ranking."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    # Verify complete non-overlapping partition of the 43 model features
    grouped_cols = [c for cols in FEATURE_GROUPS.values() for c in cols]
    if len(grouped_cols) != len(set(grouped_cols)) or set(grouped_cols) != set(X_eval.columns):
        missing = sorted(set(X_eval.columns) - set(grouped_cols))
        extra = sorted(set(grouped_cols) - set(X_eval.columns))
        raise ValueError(f"FEATURE_GROUPS mismatch: missing={missing}, extra={extra}")

    rng = np.random.default_rng(random_state)
    y_arr = np.asarray(y_eval, dtype=np.int64)
    base_prob = validate_probabilities(pipeline.predict_proba(X_eval)[:, 1], len(y_arr))
    base_pr = float(average_precision_score(y_arr, base_prob))
    base_auc = float(roc_auc_score(y_arr, base_prob))

    rows: list[dict[str, Any]] = []
    for gname, cols in FEATURE_GROUPS.items():
        pr_drops: list[float] = []
        auc_drops: list[float] = []
        for _ in range(n_repeats):
            perm_idx = rng.permutation(len(X_eval))
            X_perm = X_eval.copy()
            for col in cols:
                X_perm[col] = X_eval[col].to_numpy()[perm_idx]
            probs = validate_probabilities(pipeline.predict_proba(X_perm)[:, 1], len(y_arr))
            pr_drops.append(base_pr - float(average_precision_score(y_arr, probs)))
            auc_drops.append(base_auc - float(roc_auc_score(y_arr, probs)))
        rows.append(
            {
                "feature_group": gname,
                "n_features": len(cols),
                "features": ", ".join(cols),
                "pr_auc_drop_mean": round(float(np.mean(pr_drops)), 6),
                "pr_auc_drop_std": round(float(np.std(pr_drops, ddof=1)), 6),
                "roc_auc_drop_mean": round(float(np.mean(auc_drops)), 6),
                "roc_auc_drop_std": round(float(np.std(auc_drops, ddof=1)), 6),
                "baseline_pr_auc": round(base_pr, 6),
                "baseline_roc_auc": round(base_auc, 6),
            }
        )
    return (
        pd.DataFrame(rows).sort_values("pr_auc_drop_mean", ascending=False).reset_index(drop=True)
    )


def select_local_explanation_cases(
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    probs: np.ndarray[Any, Any],
    contrib_df: pd.DataFrame,
    base_value: float,
    *,
    threshold: float,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Select 6 representative anonymized cases (TP, TN, FP, FN, high & low confidence)."""
    y_arr = np.asarray(y_eval, dtype=np.int64)
    p_arr = validate_probabilities(probs, expected_len=len(y_arr))
    pred = (p_arr >= threshold).astype(np.int64)

    tp_idx = np.where((y_arr == 1) & (pred == 1))[0]
    tn_idx = np.where((y_arr == 0) & (pred == 0))[0]
    fp_idx = np.where((y_arr == 0) & (pred == 1))[0]
    fn_idx = np.where((y_arr == 1) & (pred == 0))[0]

    def _pick_quantile(idxs: np.ndarray[Any, Any], q: float) -> int:
        if len(idxs) == 0:
            raise ValueError("Cannot select local example from an empty outcome quadrant.")
        order = idxs[np.argsort(p_arr[idxs])]
        pos = min(len(order) - 1, max(0, int(round(q * (len(order) - 1)))))
        return int(order[pos])

    def _pick_closest_above(t: float) -> int:
        above = np.where(p_arr >= t)[0]
        if len(above) == 0:
            return int(np.argmax(p_arr))
        return int(above[np.argmin(np.abs(p_arr[above] - t))])

    def _pick_closest_below(t: float) -> int:
        below = np.where(p_arr < t)[0]
        if len(below) == 0:
            return int(np.argmin(p_arr))
        return int(below[np.argmin(np.abs(p_arr[below] - t))])

    selected_specs: list[tuple[str, str, int]] = [
        ("LC-01", "high_conf_true_positive", _pick_quantile(tp_idx, 0.95)),
        ("LC-02", "high_conf_true_negative", _pick_quantile(tn_idx, 0.05)),
        ("LC-03", "high_conf_false_positive", _pick_quantile(fp_idx, 0.98)),
        ("LC-04", "high_conf_false_negative", _pick_quantile(fn_idx, 0.05)),
        ("LC-05", "low_conf_above_threshold", _pick_closest_above(threshold)),
        ("LC-06", "low_conf_below_threshold", _pick_closest_below(threshold)),
    ]

    # Deduplicate if small fixture collides
    seen: set[int] = set()
    cases: list[dict[str, Any]] = []
    for case_id, case_type, pos in selected_specs:
        if pos in seen:
            continue
        seen.add(pos)
        row_contrib = contrib_df.iloc[pos]
        row_vals = X_eval.iloc[pos]
        sorted_pos = row_contrib.sort_values(ascending=False)
        sorted_neg = row_contrib.sort_values(ascending=True)

        def _fmt(series: pd.Series, rv: pd.Series = row_vals) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for feat, val in series.head(top_k).items():
                raw_v = rv[str(feat)]
                out.append(
                    {
                        "feature": str(feat),
                        "feature_value": None if pd.isna(raw_v) else round(float(raw_v), 4),
                        "contribution": round(float(val), 6),
                    }
                )
            return out

        pred_p = float(p_arr[pos])
        reconstructed = float(base_value + row_contrib.sum())
        cases.append(
            {
                "case_id": case_id,
                "case_type": case_type,
                "dataset_split": "validation",
                "anonymized_row_ref": f"VAL-IDX-{pos:04d}",
                "predicted_probability": round(pred_p, 6),
                "base_value": round(float(base_value), 6),
                "threshold": round(float(threshold), 4),
                "predicted_class": int(pred[pos]),
                "actual_class": int(y_arr[pos]),
                "outcome_bucket": (
                    "TP"
                    if (y_arr[pos] == 1 and pred[pos] == 1)
                    else "TN"
                    if (y_arr[pos] == 0 and pred[pos] == 0)
                    else "FP"
                    if (y_arr[pos] == 0 and pred[pos] == 1)
                    else "FN"
                ),
                "additivity_error": float(abs(reconstructed - pred_p)),
                "top_risk_increasing_features": _fmt(sorted_pos),
                "top_risk_decreasing_features": _fmt(sorted_neg),
                "limitation_note": (
                    "Saabas tree-path contributions describe associative model splits for this "
                    "account only; they do not prove causal default drivers or legal "
                    "adverse-action reason codes."
                ),
            }
        )
    return cases


def load_validation_eval_data(data_dir: Path = DEFAULT_DATA_DIR) -> tuple[pd.DataFrame, pd.Series]:
    """Load held-out validation features and target without touching X_test.csv."""
    X_val = pd.read_csv(data_dir / "X_validation.csv")
    y_val = pd.read_csv(data_dir / "y_validation.csv")[TARGET_COLUMN].astype(int)
    validate_feature_matrix(X_val, expect_engineered=True, expected_rows=len(y_val))
    if list(X_val.columns) != list(ALL_MODEL_FEATURE_COLUMNS):
        raise ValueError("X_validation column schema/order mismatch against frozen feature list.")
    return X_val, y_val
