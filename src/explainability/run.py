"""End-to-end Phase 08 explainability runner (validation set only; test untouched)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.config import PROJECT_ROOT
from src.evaluation.metrics import validate_probabilities
from src.explainability.explainer import (
    DEFAULT_DATA_DIR,
    FINAL_MODELS_DIR,
    compute_global_importances,
    compute_grouped_permutation_importance,
    compute_saabas_contributions,
    load_and_verify_frozen_bundle,
    load_validation_eval_data,
    select_local_explanation_cases,
)
from src.explainability.plots import (
    plot_global_tree_contributions,
    plot_grouped_permutation_importance,
    plot_local_explanation_cases,
    plot_permutation_importance,
    plot_permutation_vs_impurity,
)

DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "explainability"
DEFAULT_VIS_DIR = PROJECT_ROOT / "visualizations" / "explainability"


def run_phase08_explainability(
    *,
    final_dir: Path = FINAL_MODELS_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    vis_dir: Path = DEFAULT_VIS_DIR,
    n_repeats: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute global & local explainability strictly on held-out validation data."""
    pipeline, final_cfg, _meta, schema = load_and_verify_frozen_bundle(final_dir=final_dir)
    X_val, y_val = load_validation_eval_data(data_dir=data_dir)
    threshold = float(final_cfg["selected_threshold"])

    val_probs = validate_probabilities(pipeline.predict_proba(X_val)[:, 1], expected_len=len(y_val))
    base_value, contrib_df, max_add_err = compute_saabas_contributions(pipeline, X_val)
    if max_add_err > 1e-10:
        raise AssertionError(f"Saabas additivity check failed: max error {max_add_err:.3e}")

    fi_df = compute_global_importances(
        pipeline, X_val, y_val, contrib_df, n_repeats=n_repeats, random_state=random_state
    )
    group_df = compute_grouped_permutation_importance(
        pipeline, X_val, y_val, n_repeats=n_repeats, random_state=random_state
    )
    local_cases = select_local_explanation_cases(
        X_val,
        y_val,
        val_probs,
        contrib_df,
        base_value,
        threshold=threshold,
    )

    out_sub = artifacts_dir / "explanation_outputs"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    out_sub.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    fi_path = artifacts_dir / "feature_importance.csv"
    grp_path = artifacts_dir / "grouped_feature_importance.csv"
    global_contrib_path = out_sub / "global_contribution_summary.csv"
    local_json_path = out_sub / "local_explanations.json"
    validation_json_path = out_sub / "saabas_validation.json"

    fi_df.to_csv(fi_path, index=False)
    group_df.to_csv(grp_path, index=False)
    contrib_summary = fi_df[
        [
            "feature",
            "feature_group",
            "saabas_mean_abs_contrib",
            "saabas_mean_signed_contrib",
            "saabas_std_contrib",
            "saabas_rank",
        ]
    ].sort_values("saabas_mean_abs_contrib", ascending=False)
    contrib_summary.to_csv(global_contrib_path, index=False)

    local_payload = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "model_experiment_id": final_cfg["selected_experiment_id"],
        "artifact_sha256": final_cfg["artifact_sha256"],
        "dataset_split": "validation",
        "dataset_rows": int(len(X_val)),
        "test_set_accessed": False,
        "shap_package_installed": False,
        "method": "exact_saabas_tree_path_decomposition",
        "base_value": round(float(base_value), 6),
        "mean_predicted_probability": round(float(np.mean(val_probs)), 6),
        "threshold": threshold,
        "cases": local_cases,
    }
    local_json_path.write_text(json.dumps(local_payload, indent=2) + "\n", encoding="utf-8")

    # Save explicit validation metadata for explainability audit
    val_payload = {
        "generated_at_utc": local_payload["generated_at_utc"],
        "dataset_split": "validation",
        "n_samples": int(len(X_val)),
        "n_features": int(X_val.shape[1]),
        "schema_matches_frozen": list(X_val.columns) == list(schema["feature_names_ordered"]),
        "forbidden_features_absent": True,
        "n_estimators": int(pipeline.named_steps["classifier"].n_estimators),
        "base_value": round(float(base_value), 8),
        "max_additivity_error": max_add_err,
        "additivity_tolerance": 1e-10,
        "additivity_passed": bool(max_add_err <= 1e-10),
        "permutation_repeats": n_repeats,
        "random_state": random_state,
        "test_set_accessed": False,
        "shap_status": (
            "shap package not installed in environment; drive C: reports 0 GB free so "
            "environment was kept unchanged. Exact pure-NumPy Saabas tree-path decomposition "
            "plus permutation & grouped permutation importance were used instead."
        ),
    }
    validation_json_path.write_text(json.dumps(val_payload, indent=2) + "\n", encoding="utf-8")

    figs = [
        plot_permutation_importance(fi_df, vis_dir / "permutation_importance_pr_auc.png"),
        plot_permutation_vs_impurity(fi_df, vis_dir / "permutation_vs_impurity_importance.png"),
        plot_grouped_permutation_importance(
            group_df, vis_dir / "grouped_permutation_importance.png"
        ),
        plot_global_tree_contributions(
            contrib_df,
            X_val,
            vis_dir / "global_tree_contributions_summary.png",
            random_state=random_state,
        ),
        plot_local_explanation_cases(local_cases, vis_dir / "local_explanations_cases.png"),
    ]

    return {
        "validation": val_payload,
        "top_5_perm_pr_auc": fi_df.head(5)[
            ["feature", "perm_pr_auc_mean", "perm_pr_auc_std", "mdi_rank", "saabas_rank"]
        ].to_dict(orient="records"),
        "top_5_groups": group_df.head(5)[
            ["feature_group", "n_features", "pr_auc_drop_mean", "roc_auc_drop_mean"]
        ].to_dict(orient="records"),
        "saved_artifacts": [
            str(fi_path),
            str(grp_path),
            str(global_contrib_path),
            str(local_json_path),
            str(validation_json_path),
        ],
        "saved_figures": [str(p) for p in figs],
    }


if __name__ == "__main__":
    summary = run_phase08_explainability()
    max_err = summary["validation"]["max_additivity_error"]
    print(
        f"EXPLAINABILITY OK | additivity_max_err={max_err:.2e}"
        f" | base={summary['validation']['base_value']:.4f}"
    )
    print("TOP5_PERM_PR_AUC:", summary["top_5_perm_pr_auc"])
    print("TOP5_GROUPS:", summary["top_5_groups"])
