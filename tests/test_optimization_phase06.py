"""Offline unit and leakage tests for Phase 06 optimization, tuning, and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from src.config import SEMANTIC_COLUMNS, TARGET_COLUMN
from src.features.feature_engineering import engineer_features
from src.models.optimization import (
    build_optimization_pipeline,
    load_optimization_config,
    run_phase06_optimization,
)
from src.preprocessing.splitting import stratified_train_val_test_split
from src.utils.model_persistence import load_model_bundle


def _make_split_dir(tmp_path: Path, n: int = 80) -> Path:
    rng = np.random.default_rng(99)
    rows: list[list[int]] = []
    for i in range(n):
        target = 1 if i < n // 4 else 0
        limit = int(rng.choice([30_000, 80_000, 150_000, 300_000]))
        pay0 = int(rng.choice([2, 3]) if target == 1 else rng.choice([-2, -1, 0]))
        pays_rest = [int(rng.choice([-1, 0, 1, 2])) for _ in range(5)]
        bills = [int(rng.integers(0, limit)) for _ in range(6)]
        pay_amts = [int(rng.integers(0, 10_000)) for _ in range(6)]
        rows.append([i + 1, limit, 1, 2, 1, 35, pay0, *pays_rest, *bills, *pay_amts, target])
    df = pd.DataFrame(rows, columns=list(SEMANTIC_COLUMNS))
    split = stratified_train_val_test_split(df, random_state=42)
    X_tr = engineer_features(split.X_train)
    X_va = engineer_features(split.X_validation)

    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    X_tr.to_csv(data_dir / "X_train.csv", index=False)
    X_va.to_csv(data_dir / "X_validation.csv", index=False)
    split.y_train.to_frame(name=TARGET_COLUMN).to_csv(data_dir / "y_train.csv", index=False)
    split.y_validation.to_frame(name=TARGET_COLUMN).to_csv(
        data_dir / "y_validation.csv", index=False
    )
    # Intentionally omit X_test.csv / y_test.csv to enforce zero test-set access.
    return data_dir


def test_optimization_config_is_valid_and_uses_alpha_api() -> None:
    cfg = load_optimization_config()
    assert cfg["refit_metric"] == "pr_auc"
    assert cfg["decision_threshold"] == 0.50
    assert cfg["random_state"] == 42
    exp_ids = [e["experiment_id"] for e in cfg["experiments"]]
    assert len(exp_ids) == len(set(exp_ids)) == 6

    for exp in cfg["experiments"]:
        pipe = build_optimization_pipeline(exp["family"], feature_set=exp["feature_set"])
        assert "preprocessor" in pipe.named_steps and "classifier" in pipe.named_steps
        if exp["family"] == "logistic_regression":
            for grid in exp["param_grid"]:
                assert "classifier__C" not in grid
                assert "classifier__alpha" in grid


def test_run_phase06_optimization_small_budget_is_leak_free_and_persistent(
    tmp_path: Path,
) -> None:
    data_dir = _make_split_dir(tmp_path, n=80)
    cfg = load_optimization_config()
    fast_cfg = {
        **cfg,
        "cv": {**cfg["cv"], "n_splits": 2},
        "experiments": [
            {
                **cfg["experiments"][0],
                "param_grid": [
                    {
                        "classifier__solver": ["lbfgs"],
                        "classifier__l1_ratio": [0.0],
                        "classifier__alpha": [1.0, 10.0],
                        "classifier__class_weight": [None],
                        "classifier__max_iter": [500],
                    }
                ],
            },
            {
                **cfg["experiments"][2],
                "n_iter": 2,
            },
            {
                **cfg["experiments"][4],
                "n_iter": 2,
                "param_distributions": {
                    **cfg["experiments"][4]["param_distributions"],
                    "classifier__n_estimators": [10],
                    "classifier__n_jobs": [1],
                },
            },
        ],
    }

    out = run_phase06_optimization(
        fast_cfg,
        data_dir=data_dir,
        baseline_models_dir=tmp_path / "no_baselines",
        models_dir=tmp_path / "opt_models",
        figures_dir=tmp_path / "figures",
        experiments_csv=tmp_path / "phase_06_experiments.csv",
        comparison_dir=tmp_path / "comparison",
        metrics_dir=tmp_path / "metrics",
        run_ablation=False,
    )

    assert out["test_set_loaded_or_evaluated"] is False
    assert out["threshold_optimized"] is False
    assert out["experiments_count"] == 3

    exp_df = pd.read_csv(tmp_path / "phase_06_experiments.csv")
    assert len(exp_df) == 3
    assert exp_df["experiment_id"].nunique() == 3

    m_path = tmp_path / "opt_models" / "P06-01-logreg-opt-unweighted.joblib"
    loaded_pipe, meta = load_model_bundle(m_path)
    X_va = pd.read_csv(data_dir / "X_validation.csv")
    probs = loaded_pipe.predict_proba(X_va)[:, 1]
    assert np.all(np.isfinite(probs)) and np.all((probs >= 0.0) & (probs <= 1.0))
    assert meta["test_set_touched"] is False
    assert "SEX" not in meta["feature_names_input"]
    assert "ID" not in meta["feature_names_input"]
