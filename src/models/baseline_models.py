"""Phase 05 baseline training, 5-fold train-only CV, evaluation, and artifact runner.

Strictly loads ONLY train and validation splits. Never opens X_test.csv or y_test.csv.

Run with:
    python -m src.models.baseline_models
"""

from __future__ import annotations

import json
import platform
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import METRICS_DIR, PROJECT_ROOT, REPORTS_DIR, TARGET_COLUMN
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.model_comparison import (
    build_comparison_table,
    generate_phase05_figures,
)
from src.experiments.experiment_tracker import ExperimentTracker
from src.features.feature_validation import validate_feature_matrix
from src.models.model_factory import build_model_pipeline, extract_model_complexity
from src.utils.model_persistence import save_model_bundle

BASELINE_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "model_baselines.json"
MODEL_COMPARISON_DIR: Path = REPORTS_DIR / "model_comparison"


def load_baseline_config(config_path: Path = BASELINE_CONFIG_PATH) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    return data


def load_train_and_validation_splits(
    data_dir: Path,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load strictly train and validation CSVs (never loads test files)."""
    X_train = pd.read_csv(data_dir / "X_train.csv")
    y_train_df = pd.read_csv(data_dir / "y_train.csv")
    X_val = pd.read_csv(data_dir / "X_validation.csv")
    y_val_df = pd.read_csv(data_dir / "y_validation.csv")

    if list(X_train.columns) != list(X_val.columns):
        raise ValueError("Train and validation column names or order do not match!")

    validate_feature_matrix(X_train, expect_engineered=True, expected_rows=len(y_train_df))
    validate_feature_matrix(X_val, expect_engineered=True, expected_rows=len(y_val_df))

    y_train = y_train_df[target_column].astype(int)
    y_val = y_val_df[target_column].astype(int)
    return X_train, y_train, X_val, y_val


def run_single_baseline(
    spec: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    threshold: float,
    cv_cfg: dict[str, Any] | None,
    models_dir: Path,
    dataset_version: str,
    random_state: int,
    run_cv: bool = True,
) -> dict[str, Any]:
    """Train one unfitted complete pipeline on X_train only, evaluate train & val, persist."""
    pipeline = build_model_pipeline(spec)
    feature_names = list(X_train.columns)

    captured_warnings: list[str] = []
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(X_train, y_train)
        train_duration = time.perf_counter() - t0
        for w in caught:
            captured_warnings.append(f"{w.category.__name__}: {w.message}")

    train_prob = pipeline.predict_proba(X_train)[:, 1]
    val_prob = pipeline.predict_proba(X_val)[:, 1]

    train_metrics = compute_classification_metrics(y_train, train_prob, threshold=threshold)
    val_metrics = compute_classification_metrics(y_val, val_prob, threshold=threshold)
    complexity = extract_model_complexity(pipeline, str(spec["family"]))

    # Train-only 5-fold StratifiedKFold CV (fresh complete pipeline per fold!)
    cv_summary: dict[str, Any] = {}
    if run_cv and cv_cfg is not None:
        cv = StratifiedKFold(
            n_splits=int(cv_cfg["n_splits"]),
            shuffle=bool(cv_cfg["shuffle"]),
            random_state=int(cv_cfg["random_state"]),
        )
        scoring = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "pr_auc": "average_precision",
            "balanced_accuracy": "balanced_accuracy",
        }
        cv_pipe = build_model_pipeline(spec)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_res = cross_validate(
                cv_pipe,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=1,
                return_train_score=False,
            )
        for metric_key in scoring:
            vals = cv_res[f"test_{metric_key}"]
            cv_summary[f"{metric_key}_mean"] = round(float(np.mean(vals)), 6)
            cv_summary[f"{metric_key}_std"] = round(float(np.std(vals, ddof=1)), 6)

    metadata: dict[str, Any] = {
        "model_name": spec["model_name"],
        "family": spec["family"],
        "preprocessing_config": spec["preprocessing_config"],
        "class_weight_mode": spec["class_weight_mode"],
        "model_params": spec["params"],
        "random_state": random_state,
        "decision_threshold": threshold,
        "dataset_version": dataset_version,
        "feature_names_input": feature_names,
        "input_feature_count": len(feature_names),
        "training_duration_s": round(train_duration, 4),
        "train_row_count": int(len(X_train)),
        "validation_row_count": int(len(X_val)),
        "test_set_touched": False,
        "complexity": complexity,
        "train_metrics": train_metrics,
        "validation_metrics": val_metrics,
        "cv_train_only_summary": cv_summary,
        "warnings": captured_warnings,
        "saved_at_utc": datetime.now(tz=UTC).isoformat(),
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "disclaimer": (
            "Educational baseline model trained on historical 2005 Taiwan credit card data. "
            "Not a production lending or credit-approval tool."
        ),
    }
    model_path, meta_path = save_model_bundle(
        pipeline,
        artifact_dir=models_dir,
        experiment_id=str(spec["experiment_id"]),
        metadata=metadata,
    )

    return {
        "experiment_id": spec["experiment_id"],
        "model_name": spec["model_name"],
        "family": spec["family"],
        "preprocessing_config": spec["preprocessing_config"],
        "class_weight_mode": spec["class_weight_mode"],
        "model_params": spec["params"],
        "notes": spec.get("notes", ""),
        "training_duration_s": round(train_duration, 4),
        "complexity": complexity,
        "train_metrics": train_metrics,
        "validation_metrics": val_metrics,
        "cv_summary": cv_summary,
        "warnings": captured_warnings,
        "model_path": str(model_path),
        "metadata_path": str(meta_path),
    }


def run_phase05_baselines(
    config: dict[str, Any] | None = None,
    *,
    data_dir: Path | None = None,
    models_dir: Path | None = None,
    figures_dir: Path | None = None,
    experiments_csv: Path | None = None,
    comparison_dir: Path | None = None,
    metrics_dir: Path | None = None,
    run_cv: bool = True,
) -> dict[str, Any]:
    """Execute all configured baseline experiments without touching the final test set."""
    cfg = config or load_baseline_config()
    d_dir = data_dir or (PROJECT_ROOT / cfg["data_dir"])
    m_dir = models_dir or (PROJECT_ROOT / cfg["models_dir"])
    f_dir = figures_dir or (PROJECT_ROOT / cfg["figures_dir"])
    e_csv = experiments_csv or (PROJECT_ROOT / cfg["experiments_csv"])
    c_dir = comparison_dir or MODEL_COMPARISON_DIR
    met_dir = metrics_dir or METRICS_DIR

    c_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val = load_train_and_validation_splits(
        d_dir, target_column=str(cfg["target_column"])
    )

    tracker = ExperimentTracker(e_csv)
    results: list[dict[str, Any]] = []
    threshold = float(cfg["decision_threshold"])
    seed = int(cfg["random_state"])

    for spec in cfg["models"]:
        res = run_single_baseline(
            spec,
            X_train,
            y_train,
            X_val,
            y_val,
            threshold=threshold,
            cv_cfg=cfg["cv"],
            models_dir=m_dir,
            dataset_version=str(cfg["dataset_version"]),
            random_state=seed,
            run_cv=run_cv,
        )
        results.append(res)
        for split_name in ("train", "validation"):
            tracker.log_result(
                experiment_id=res["experiment_id"],
                model_name=res["model_name"],
                model_config=res["model_params"],
                preprocessing_config=res["preprocessing_config"],
                random_state=seed,
                training_duration_s=res["training_duration_s"],
                split_name=split_name,
                metrics=res[f"{split_name}_metrics"],
                complexity=res["complexity"],
                notes=res["notes"],
                warnings_list=res["warnings"],
            )

    tracker.save()
    train_df = build_comparison_table(results, split="train")
    val_df = build_comparison_table(results, split="validation")
    train_df.to_csv(c_dir / "phase_05_train_comparison.csv", index=False)
    val_df.to_csv(c_dir / "phase_05_validation_comparison.csv", index=False)

    cv_rows = [
        {"experiment_id": r["experiment_id"], "model_name": r["model_name"], **r["cv_summary"]}
        for r in results
        if r["cv_summary"]
    ]
    if cv_rows:
        pd.DataFrame(cv_rows).to_csv(met_dir / "phase_05_cv_results.csv", index=False)

    saved_figs = generate_phase05_figures(train_df, val_df, f_dir)

    summary = {
        "phase": "05",
        "created_at_utc": datetime.now(tz=UTC).isoformat(),
        "random_state": seed,
        "decision_threshold": threshold,
        "test_set_loaded_or_evaluated": False,
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "feature_count": int(X_train.shape[1]),
        "experiments_count": len(results),
        "saved_figures": [str(p) for p in saved_figs],
        "experiments_csv": str(e_csv),
        "results": results,
    }
    (met_dir / "phase_05_baseline_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_phase05_baselines(run_cv=True)
    print(
        f"Phase 05 complete | models={out['experiments_count']} | "
        f"figures={len(out['saved_figures'])} | test_touched={out['test_set_loaded_or_evaluated']}"
    )
    for item in out["results"]:
        vm = item["validation_metrics"]
        print(
            f"  {item['experiment_id']:28s} | acc={vm['accuracy']:.4f} "
            f"P={vm['precision']:.4f} R={vm['recall']:.4f} F1={vm['f1']:.4f} "
            f"AUC={vm['roc_auc']:.4f} PR={vm['pr_auc']:.4f} "
            f"Brier={vm['brier_score']:.4f} t={item['training_duration_s']:.2f}s"
        )
