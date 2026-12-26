"""Phase 07 workflow: freeze final model before running ONE untouched test evaluation.

Enforces strict two-stage separation:
1. ``freeze_final_model()`` reads ONLY train & validation splits + Phase 06 optimized bundles.
2. ``evaluate_frozen_model_on_test()`` requires ``frozen=True`` and refuses repeat runs once
   ``test_evaluation_lock.json`` exists.

Run with:
    python -m src.models.final_evaluation
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import classification_report, log_loss

from src.config import (
    METRICS_DIR,
    PRIMARY_FEATURE_COLUMNS,
    PROJECT_ROOT,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from src.evaluation.calibration_and_threshold import (
    compute_expected_calibration_error,
    compute_stratified_bootstrap_cis,
    evaluate_calibration_candidates,
    select_threshold_scenarios,
    sweep_thresholds,
)
from src.evaluation.metrics import compute_classification_metrics, validate_probabilities
from src.evaluation.phase07_plots import (
    plot_calibration_comparison_validation,
    plot_final_test_evaluation_figures,
    plot_threshold_optimization_validation,
)
from src.features.feature_definitions import ALL_MODEL_FEATURE_COLUMNS, FORBIDDEN_MODEL_COLUMNS
from src.features.feature_validation import validate_feature_matrix
from src.models.baseline_models import load_train_and_validation_splits
from src.utils.model_persistence import load_model_bundle

FINAL_MODELS_DIR: Path = PROJECT_ROOT / "models" / "final"
PHASE_07_FIGURES_DIR: Path = REPORTS_DIR / "figures" / "phase_07"
MODEL_COMPARISON_DIR: Path = REPORTS_DIR / "model_comparison"
DEFAULT_DATA_DIR: Path = PROJECT_ROOT / "data" / "processed" / "phase_04"
DEFAULT_OPT_DIR: Path = PROJECT_ROOT / "models" / "optimized"
SELECTED_EXPERIMENT_ID: str = "P06-05-rf-opt-unweighted"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def freeze_final_model(
    *,
    selected_experiment_id: str = SELECTED_EXPERIMENT_ID,
    data_dir: Path = DEFAULT_DATA_DIR,
    opt_models_dir: Path = DEFAULT_OPT_DIR,
    final_dir: Path = FINAL_MODELS_DIR,
    figures_dir: Path = PHASE_07_FIGURES_DIR,
    metrics_dir: Path = METRICS_DIR,
    reports_dir: Path = REPORTS_DIR,
    cv_n_splits: int = 5,
    random_state: int = 42,
    model_version: str = "1.0.0",
) -> dict[str, Any]:
    """Select, calibrate (train-CV only), tune threshold (val only), and freeze final bundle.

    NEVER loads X_test.csv or y_test.csv.
    """
    final_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val = load_train_and_validation_splits(
        data_dir, target_column=TARGET_COLUMN
    )
    cand_path = opt_models_dir / f"{selected_experiment_id}.joblib"
    base_pipe, cand_meta = load_model_bundle(cand_path)

    # 1. Probability calibration comparison (train-CV fit, validation comparison)
    cal_result = evaluate_calibration_candidates(
        base_pipe,
        X_train,
        y_train,
        X_val,
        y_val,
        cv_n_splits=cv_n_splits,
        random_state=random_state,
    )
    cal_df: pd.DataFrame = cal_result["comparison_table"]
    cal_df.to_csv(metrics_dir / "phase_07_calibration_comparison.csv", index=False)
    plot_calibration_comparison_validation(
        cal_df,
        cal_result["all_val_probs"],
        cal_result["reliability_curves"],
        figures_dir / "calibration_comparison_validation.png",
    )

    chosen_method = str(cal_result["chosen_method"])
    final_estimator = cal_result["chosen_estimator"]
    val_probs = cal_result["chosen_val_probs"]

    # 2. Decision threshold optimization strictly on validation probabilities
    sweep_df = sweep_thresholds(y_val, val_probs)
    sweep_df.to_csv(metrics_dir / "phase_07_threshold_sweep.csv", index=False)
    scenarios = select_threshold_scenarios(sweep_df)
    selected_threshold = float(scenarios["max_f1_primary"]["threshold"])

    sens_rows = [{"scenario": k, **v} for k, v in scenarios.items()]
    pd.DataFrame(sens_rows).to_csv(metrics_dir / "phase_07_threshold_sensitivity.csv", index=False)

    plot_threshold_optimization_validation(
        sweep_df,
        selected_threshold,
        figures_dir / "threshold_optimization_validation.png",
    )

    val_metrics_star = compute_classification_metrics(
        y_val, val_probs, threshold=selected_threshold
    )
    val_metrics_050 = compute_classification_metrics(y_val, val_probs, threshold=0.50)

    # 3. Persist frozen final pipeline & complete metadata BEFORE accessing test data
    model_path = final_dir / "final_credit_scoring_pipeline.joblib"
    joblib.dump(final_estimator, model_path, compress=3)
    model_sha = _sha256_file(model_path)

    feature_schema = {
        "input_feature_count": int(len(X_train.columns)),
        "feature_names_ordered": list(X_train.columns),
        "raw_primary_columns_19": list(PRIMARY_FEATURE_COLUMNS),
        "forbidden_excluded_columns": sorted(FORBIDDEN_MODEL_COLUMNS),
        "target_column": TARGET_COLUMN,
        "positive_class": 1,
        "negative_class": 0,
    }
    (final_dir / "final_feature_schema.json").write_text(
        json.dumps(feature_schema, indent=2) + "\n", encoding="utf-8"
    )

    threshold_config = {
        "primary_objective": "Maximize F1-score for positive class (default = 1) on validation set",
        "selected_threshold": selected_threshold,
        "reference_threshold": 0.50,
        "rationale": (
            f"At fixed t=0.50, validation recall is {val_metrics_050['recall']:.4f} "
            f"(F1={val_metrics_050['f1']:.4f}). Moving to validation F1-optimal "
            f"t*={selected_threshold:.2f} balances recall ({val_metrics_star['recall']:.4f}) "
            f"and precision ({val_metrics_star['precision']:.4f}), achieving "
            f"F1={val_metrics_star['f1']:.4f}. No bank-specific cost matrix is assumed; "
            "hypothetical cost scenarios (2:1, 3:1, 5:1) are saved for sensitivity context only."
        ),
        "scenarios_validation": scenarios,
    }
    (final_dir / "final_threshold_config.json").write_text(
        json.dumps(threshold_config, indent=2) + "\n", encoding="utf-8"
    )

    final_config = {
        "frozen": True,
        "frozen_at_utc": datetime.now(tz=UTC).isoformat(),
        "model_version": model_version,
        "selected_experiment_id": selected_experiment_id,
        "model_name": cand_meta["model_name"],
        "family": cand_meta["family"],
        "best_params": cand_meta["best_params"],
        "calibration_method": chosen_method,
        "calibration_rationale": cal_result["rationale"],
        "selected_threshold": selected_threshold,
        "random_state": random_state,
        "cv_n_splits": cv_n_splits,
        "artifact_filename": model_path.name,
        "artifact_sha256": model_sha,
        "artifact_size_bytes": int(model_path.stat().st_size),
        "selection_rationale": (
            "Selected P06-05-rf-opt-unweighted (RandomForest, 300 trees, depth=6, "
            "min_samples_leaf=20, max_features=0.4, entropy) strictly using CV & validation: "
            "highest validation PR-AUC (0.5577), tied-highest ROC-AUC (0.7794), lowest Brier "
            "(0.1358, mean p=0.2201 vs 0.2211 base rate), highest precision (0.6629), tight "
            "generalization (+0.0323 ROC-AUC / +0.0518 PR-AUC gap), and compact 1.08 MB size. "
            "Preferred over balanced RF (worse Brier 0.1799) and L1 LogReg (0.5302 PR-AUC; kept "
            "as secondary interpretable benchmark)."
        ),
    }
    (final_dir / "final_model_config.json").write_text(
        json.dumps(final_config, indent=2) + "\n", encoding="utf-8"
    )

    model_metadata = {
        **final_config,
        "dataset_version": cand_meta["dataset_version"],
        "cv_summary_train_only": cand_meta["cv_summary"],
        "validation_metrics_at_selected_threshold": val_metrics_star,
        "validation_metrics_at_0_50": val_metrics_050,
        "calibration_comparison_validation": cal_df.to_dict(orient="records"),
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "disclaimer": (
            "Educational credit-default risk estimator trained on historical 2005 Taiwan "
            "credit card data (UCI ID 350, CC BY 4.0). Not a real-world lending approval "
            "or rejection system, not audited for legal compliance."
        ),
    }
    (final_dir / "final_model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2) + "\n", encoding="utf-8"
    )

    repro_config = {
        "random_state": random_state,
        "split_strategy": "stratified_two_stage_70_15_15",
        "expected_raw_sha256": "45BCF4DF62FF2E237A74EB155CABFB4BBBC171219A0637DAEF44FDAD07503DD0",
        "expected_validated_sha256": (
            "53AA6200256BE217C95EF227731905CB563907988D6E5B2C7D4647CDD88FE997"
        ),
        "input_data_dir": str(data_dir),
        "freeze_command": "python -m src.models.final_evaluation",
        "package_versions": model_metadata["package_versions"],
    }
    (final_dir / "reproducibility_config.json").write_text(
        json.dumps(repro_config, indent=2) + "\n", encoding="utf-8"
    )

    # Tracked snapshot inside reports/ (since models/final/*.joblib is gitignored)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "phase_07_final_config.json").write_text(
        json.dumps(final_config, indent=2) + "\n", encoding="utf-8"
    )
    return model_metadata


def evaluate_frozen_model_on_test(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    final_dir: Path = FINAL_MODELS_DIR,
    figures_dir: Path = PHASE_07_FIGURES_DIR,
    metrics_dir: Path = METRICS_DIR,
    comparison_dir: Path = MODEL_COMPARISON_DIR,
    n_bootstrap: int = 2000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run the SINGLE untouched test-set evaluation on an already-frozen final artifact."""
    config_path = final_dir / "final_model_config.json"
    meta_path = final_dir / "final_model_metadata.json"
    lock_path = final_dir / "test_evaluation_lock.json"

    if not config_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError("Final model is not frozen yet; run freeze_final_model() first.")
    if lock_path.is_file():
        raise RuntimeError(
            f"Final test evaluation already executed (lock exists: {lock_path}). "
            "Refusing to re-evaluate test set to prevent test-set peeking."
        )

    final_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if final_cfg.get("frozen") is not True:
        raise RuntimeError("Final model config must have frozen=True before test evaluation.")

    model_path = final_dir / str(final_cfg["artifact_filename"])
    actual_sha = _sha256_file(model_path)
    if actual_sha != str(final_cfg["artifact_sha256"]).upper():
        raise ValueError(
            f"Frozen artifact SHA-256 mismatch! Expected {final_cfg['artifact_sha256']}, "
            f"got {actual_sha}."
        )

    model_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    threshold = float(final_cfg["selected_threshold"])
    final_estimator = joblib.load(model_path)

    # Load untouched test set ONCE
    X_test = pd.read_csv(data_dir / "X_test.csv")
    y_test = pd.read_csv(data_dir / "y_test.csv")[TARGET_COLUMN].astype(int)
    validate_feature_matrix(X_test, expect_engineered=True, expected_rows=len(y_test))
    if list(X_test.columns) != list(ALL_MODEL_FEATURE_COLUMNS):
        raise ValueError("X_test column schema/order mismatch against frozen feature contract.")

    test_prob = validate_probabilities(
        final_estimator.predict_proba(X_test)[:, 1], expected_len=len(y_test)
    )
    test_metrics_star = compute_classification_metrics(y_test, test_prob, threshold=threshold)
    test_metrics_050 = compute_classification_metrics(y_test, test_prob, threshold=0.50)
    test_ece = compute_expected_calibration_error(y_test, test_prob, n_bins=10)
    test_log_loss = float(log_loss(y_test, np.clip(test_prob, 1e-12, 1.0 - 1e-12), labels=[0, 1]))
    test_pred_star = (test_prob >= threshold).astype(np.int64)
    cls_report = classification_report(
        y_test,
        test_pred_star,
        labels=[0, 1],
        target_names=["No Default (0)", "Default (1)"],
        output_dict=True,
        zero_division=0,
    )
    bootstrap_cis = compute_stratified_bootstrap_cis(
        y_test,
        test_prob,
        threshold=threshold,
        n_bootstrap=n_bootstrap,
        ci_level=0.95,
        random_state=random_state,
    )

    # Build CV vs Val vs Test comparison table
    cv_s = model_meta["cv_summary_train_only"]
    vm = model_meta["validation_metrics_at_selected_threshold"]
    comp_rows = [
        {
            "split": "Train 5-Fold CV (t=0.50)",
            "roc_auc": cv_s["cv_roc_auc_mean"],
            "pr_auc": cv_s["cv_pr_auc_mean"],
            "f1": cv_s["cv_f1_mean"],
            "recall": cv_s["cv_recall_mean"],
            "precision": cv_s["cv_precision_mean"],
            "balanced_accuracy": cv_s["cv_balanced_accuracy_mean"],
            "brier_score": np.nan,
        },
        {
            "split": f"Validation (t*={threshold:.2f})",
            "roc_auc": vm["roc_auc"],
            "pr_auc": vm["pr_auc"],
            "f1": vm["f1"],
            "recall": vm["recall"],
            "precision": vm["precision"],
            "balanced_accuracy": vm["balanced_accuracy"],
            "brier_score": vm["brier_score"],
        },
        {
            "split": f"Untouched Test (t*={threshold:.2f})",
            "roc_auc": test_metrics_star["roc_auc"],
            "pr_auc": test_metrics_star["pr_auc"],
            "f1": test_metrics_star["f1"],
            "recall": test_metrics_star["recall"],
            "precision": test_metrics_star["precision"],
            "balanced_accuracy": test_metrics_star["balanced_accuracy"],
            "brier_score": test_metrics_star["brier_score"],
        },
    ]
    comp_df = pd.DataFrame(comp_rows)
    comparison_dir.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(comparison_dir / "phase_07_cv_val_test_comparison.csv", index=False)

    saved_figs = plot_final_test_evaluation_figures(
        y_test=y_test.to_numpy(),
        test_prob=test_prob,
        test_metrics_star=test_metrics_star,
        test_metrics_050=test_metrics_050,
        bootstrap_cis=bootstrap_cis,
        comparison_df=comp_df,
        figures_dir=figures_dir,
    )

    final_results = {
        "phase": "07",
        "evaluated_at_utc": datetime.now(tz=UTC).isoformat(),
        "model_version": final_cfg["model_version"],
        "selected_experiment_id": final_cfg["selected_experiment_id"],
        "calibration_method": final_cfg["calibration_method"],
        "frozen_threshold": threshold,
        "artifact_sha256": actual_sha,
        "test_row_count": int(len(y_test)),
        "test_positive_count": int(y_test.sum()),
        "test_base_rate": round(float(y_test.mean()), 6),
        "test_mean_predicted_prob": round(float(test_prob.mean()), 6),
        "test_ece_10_quantile": test_ece,
        "test_log_loss": round(test_log_loss, 6),
        "test_metrics_at_frozen_threshold": test_metrics_star,
        "test_metrics_at_reference_0_50": test_metrics_050,
        "bootstrap_95_ci_at_frozen_threshold": bootstrap_cis,
        "bootstrap_resamples": n_bootstrap,
        "classification_report_dict": cls_report,
        "saved_figures": [str(p) for p in saved_figs],
    }

    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "phase_07_final_test_metrics.json").write_text(
        json.dumps(final_results, indent=2) + "\n", encoding="utf-8"
    )
    (final_dir / "final_test_evaluation_metrics.json").write_text(
        json.dumps(final_results, indent=2) + "\n", encoding="utf-8"
    )

    lock_record = {
        "locked": True,
        "evaluated_at_utc": final_results["evaluated_at_utc"],
        "artifact_sha256": actual_sha,
        "frozen_threshold": threshold,
        "test_row_count": int(len(y_test)),
        "note": "One-shot final test evaluation completed. Do not tune or re-run on X_test.",
    }
    lock_path.write_text(json.dumps(lock_record, indent=2) + "\n", encoding="utf-8")
    return final_results


if __name__ == "__main__":
    frozen_meta = freeze_final_model()
    print(
        f"FROZEN | model={frozen_meta['selected_experiment_id']} | "
        f"cal={frozen_meta['calibration_method']} | "
        f"t*={frozen_meta['selected_threshold']:.2f} | "
        f"val_F1={frozen_meta['validation_metrics_at_selected_threshold']['f1']:.4f} | "
        f"val_Brier={frozen_meta['validation_metrics_at_selected_threshold']['brier_score']:.4f}"
    )
    test_res = evaluate_frozen_model_on_test()
    tm = test_res["test_metrics_at_frozen_threshold"]
    ci = test_res["bootstrap_95_ci_at_frozen_threshold"]
    print(
        f"FINAL TEST | n={test_res['test_row_count']:,} | t*={test_res['frozen_threshold']:.2f} | "
        f"Acc={tm['accuracy']:.4f} P={tm['precision']:.4f} R={tm['recall']:.4f} "
        f"F1={tm['f1']:.4f} [{ci['f1']['ci_low']:.4f},{ci['f1']['ci_high']:.4f}] | "
        f"AUC={tm['roc_auc']:.4f} [{ci['roc_auc']['ci_low']:.4f},{ci['roc_auc']['ci_high']:.4f}] | "
        f"PR={tm['pr_auc']:.4f} [{ci['pr_auc']['ci_low']:.4f},{ci['pr_auc']['ci_high']:.4f}] | "
        f"Brier={tm['brier_score']:.4f} ECE={test_res['test_ece_10_quantile']:.4f}"
    )
