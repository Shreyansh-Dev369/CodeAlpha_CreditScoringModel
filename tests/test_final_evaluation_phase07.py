"""Offline unit tests for Phase 07 calibration, threshold optimization, freeze & test lock."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from src.config import SEMANTIC_COLUMNS, TARGET_COLUMN
from src.evaluation.calibration_and_threshold import (
    compute_expected_calibration_error,
    compute_stratified_bootstrap_cis,
    evaluate_calibration_candidates,
    select_threshold_scenarios,
    sweep_thresholds,
)
from src.features.feature_engineering import engineer_features
from src.models.final_evaluation import evaluate_frozen_model_on_test, freeze_final_model
from src.preprocessing.pipelines import build_tree_preprocessing_pipeline
from src.preprocessing.splitting import stratified_train_val_test_split
from src.utils.model_persistence import save_model_bundle


def _make_splits(tmp_path: Path, n: int = 120) -> tuple[Path, Path]:
    rng = np.random.default_rng(2026)
    rows: list[list[int]] = []
    for i in range(n):
        target = 1 if i < n // 4 else 0
        limit = int(rng.choice([30_000, 80_000, 150_000, 300_000]))
        pay0 = int(rng.choice([1, 2, 3]) if target == 1 else rng.choice([-2, -1, 0, 1]))
        pays_rest = [int(rng.choice([-1, 0, 1, 2])) for _ in range(5)]
        bills = [int(rng.integers(0, limit)) for _ in range(6)]
        pay_amts = [int(rng.integers(0, 10_000)) for _ in range(6)]
        rows.append([i + 1, limit, 1, 2, 1, 35, pay0, *pays_rest, *bills, *pay_amts, target])
    df = pd.DataFrame(rows, columns=list(SEMANTIC_COLUMNS))
    split = stratified_train_val_test_split(df, random_state=42)

    data_dir = tmp_path / "data"
    opt_dir = tmp_path / "opt"
    data_dir.mkdir(parents=True, exist_ok=True)
    X_tr = engineer_features(split.X_train)
    X_va = engineer_features(split.X_validation)
    X_te = engineer_features(split.X_test)
    X_tr.to_csv(data_dir / "X_train.csv", index=False)
    X_va.to_csv(data_dir / "X_validation.csv", index=False)
    X_te.to_csv(data_dir / "X_test.csv", index=False)
    split.y_train.to_frame(name=TARGET_COLUMN).to_csv(data_dir / "y_train.csv", index=False)
    split.y_validation.to_frame(name=TARGET_COLUMN).to_csv(
        data_dir / "y_validation.csv", index=False
    )
    split.y_test.to_frame(name=TARGET_COLUMN).to_csv(data_dir / "y_test.csv", index=False)

    pre = build_tree_preprocessing_pipeline(include_engineered=True, from_raw_19=False)
    pipe = Pipeline(
        [
            ("preprocessor", pre.named_steps["preprocessor"]),
            ("classifier", RandomForestClassifier(n_estimators=15, max_depth=4, random_state=42)),
        ]
    )
    pipe.fit(X_tr, split.y_train)
    save_model_bundle(
        pipe,
        artifact_dir=opt_dir,
        experiment_id="P06-05-rf-opt-unweighted",
        metadata={
            "model_name": "RF (test)",
            "family": "random_forest",
            "best_params": {"n_estimators": 15, "max_depth": 4},
            "dataset_version": "synthetic",
            "cv_summary": {
                "cv_roc_auc_mean": 0.8,
                "cv_pr_auc_mean": 0.7,
                "cv_f1_mean": 0.6,
                "cv_recall_mean": 0.6,
                "cv_precision_mean": 0.6,
                "cv_balanced_accuracy_mean": 0.7,
            },
        },
    )
    return data_dir, opt_dir


def test_threshold_sweep_ece_and_bootstrap_cis() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    sweep = sweep_thresholds(y_true, y_prob, thresholds=np.array([0.25, 0.50, 0.75]))
    scenarios = select_threshold_scenarios(sweep)
    assert scenarios["max_f1_primary"]["threshold"] == pytest.approx(0.50)
    assert scenarios["max_f1_primary"]["f1"] == pytest.approx(1.0)

    # Known ECE: probs [0, 1], labels [0, 1] => 0.0
    assert (
        compute_expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0]), n_bins=2) == 0.0
    )

    cis = compute_stratified_bootstrap_cis(
        y_true, y_prob, threshold=0.50, n_bootstrap=50, random_state=42
    )
    assert cis["roc_auc"]["ci_low"] <= cis["roc_auc"]["ci_high"]
    assert 0.0 <= cis["f1"]["ci_low"] <= cis["f1"]["ci_high"] <= 1.0


def test_freeze_before_test_and_one_shot_lock_enforced(tmp_path: Path) -> None:
    data_dir, opt_dir = _make_splits(tmp_path, n=120)
    final_dir = tmp_path / "final"
    fig_dir = tmp_path / "figures"
    met_dir = tmp_path / "metrics"
    rep_dir = tmp_path / "reports"
    comp_dir = tmp_path / "comparison"

    # Cannot evaluate before freezing
    with pytest.raises(FileNotFoundError, match="not frozen"):
        evaluate_frozen_model_on_test(data_dir=data_dir, final_dir=final_dir)

    meta = freeze_final_model(
        data_dir=data_dir,
        opt_models_dir=opt_dir,
        final_dir=final_dir,
        figures_dir=fig_dir,
        metrics_dir=met_dir,
        reports_dir=rep_dir,
        cv_n_splits=2,
        random_state=42,
    )
    assert meta["frozen"] is True
    assert not (final_dir / "test_evaluation_lock.json").exists()
    assert (final_dir / "final_credit_scoring_pipeline.joblib").is_file()
    assert (final_dir / "final_feature_schema.json").is_file()

    # Calibration helper also works cleanly
    X_tr = pd.read_csv(data_dir / "X_train.csv")
    y_tr = pd.read_csv(data_dir / "y_train.csv")[TARGET_COLUMN]
    X_va = pd.read_csv(data_dir / "X_validation.csv")
    y_va = pd.read_csv(data_dir / "y_validation.csv")[TARGET_COLUMN]
    base_p = __import__("joblib").load(opt_dir / "P06-05-rf-opt-unweighted.joblib")
    cal_out = evaluate_calibration_candidates(base_p, X_tr, y_tr, X_va, y_va, cv_n_splits=2)
    assert cal_out["chosen_method"] in {"none_raw", "sigmoid", "isotonic"}

    # First test evaluation succeeds and creates lock
    res = evaluate_frozen_model_on_test(
        data_dir=data_dir,
        final_dir=final_dir,
        figures_dir=fig_dir,
        metrics_dir=met_dir,
        comparison_dir=comp_dir,
        n_bootstrap=40,
        random_state=42,
    )
    assert (final_dir / "test_evaluation_lock.json").is_file()
    assert 0.0 <= res["test_metrics_at_frozen_threshold"]["roc_auc"] <= 1.0
    assert len(res["saved_figures"]) == 5

    # Second call MUST refuse to prevent test-set peeking
    with pytest.raises(RuntimeError, match="already executed"):
        evaluate_frozen_model_on_test(data_dir=data_dir, final_dir=final_dir)

    cfg_disk = json.loads((final_dir / "final_model_config.json").read_text(encoding="utf-8"))
    assert cfg_disk["frozen"] is True
