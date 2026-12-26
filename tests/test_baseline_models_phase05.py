"""Offline unit tests for Phase 05 baseline models, metrics, tracker, and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from src.config import PRIMARY_FEATURE_COLUMNS, SEMANTIC_COLUMNS, TARGET_COLUMN
from src.evaluation.metrics import compute_classification_metrics, validate_probabilities
from src.experiments.experiment_tracker import ExperimentTracker
from src.features.feature_engineering import engineer_features
from src.models.baseline_models import load_baseline_config, run_phase05_baselines
from src.models.model_factory import build_model_pipeline
from src.preprocessing.splitting import stratified_train_val_test_split
from src.utils.model_persistence import load_model_bundle, save_model_bundle


def _make_engineered_splits(tmp_path: Path, n: int = 80) -> tuple[pd.DataFrame, pd.Series, Path]:
    rng = np.random.default_rng(123)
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
    # Intentionally omit X_test.csv / y_test.csv to prove runner never loads test data!
    return X_tr, split.y_train, data_dir


def test_metrics_exact_calculations_and_edge_cases() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.7, 0.4, 0.9])  # At t=0.5 => pred [0,1,0,1] => TN=1 FP=1 FN=1 TP=1
    m = compute_classification_metrics(y_true, y_prob, threshold=0.50)

    assert m["tn"] == 1 and m["fp"] == 1 and m["fn"] == 1 and m["tp"] == 1
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(0.5)
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    assert m["mcc"] == pytest.approx(0.0)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["brier_score"] == pytest.approx(((0.1**2) + (0.7**2) + (0.6**2) + (0.1**2)) / 4.0)

    # Single-class y_true returns None cleanly for AUC/PR-AUC without crashing
    m_one = compute_classification_metrics(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.8]))
    assert m_one["roc_auc"] is None
    assert m_one["pr_auc"] is None
    assert m_one["precision"] == 0.0
    assert m_one["recall"] == 0.0

    with pytest.raises(ValueError, match="out of"):
        validate_probabilities(np.array([0.2, 1.5]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_probabilities(np.array([0.2, np.nan]))


def test_model_factory_builds_all_configured_pipelines() -> None:
    cfg = load_baseline_config()
    assert len(cfg["models"]) == 8
    for spec in cfg["models"]:
        pipe = build_model_pipeline(spec)
        assert isinstance(pipe, Pipeline)
        assert "preprocessor" in pipe.named_steps
        assert "classifier" in pipe.named_steps


def test_persistence_round_trip_and_tracker_csv(tmp_path: Path) -> None:
    X_tr, y_tr, _ = _make_engineered_splits(tmp_path)
    cfg = load_baseline_config()
    spec = cfg["models"][2]  # logreg baseline
    pipe = build_model_pipeline(spec)
    pipe.fit(X_tr, y_tr)
    orig_probs = pipe.predict_proba(X_tr)[:, 1]

    m_path, meta_path = save_model_bundle(
        pipe,
        artifact_dir=tmp_path / "models",
        experiment_id="TEST-EXP",
        metadata={"model_name": spec["model_name"], "random_state": 42},
    )
    assert m_path.is_file() and meta_path.is_file()

    loaded_pipe, meta = load_model_bundle(m_path)
    np.testing.assert_allclose(loaded_pipe.predict_proba(X_tr)[:, 1], orig_probs)
    assert meta["experiment_id"] == "TEST-EXP"

    # Tracker CSV output
    tracker = ExperimentTracker(tmp_path / "exp.csv")
    metrics = compute_classification_metrics(y_tr, orig_probs)
    tracker.log_result(
        experiment_id="TEST-EXP",
        model_name=spec["model_name"],
        model_config=spec["params"],
        preprocessing_config=spec["preprocessing_config"],
        random_state=42,
        training_duration_s=0.1,
        split_name="train",
        metrics=metrics,
    )
    out_csv = tracker.save()
    saved_df = pd.read_csv(out_csv)
    assert len(saved_df) == 1
    assert saved_df.loc[0, "experiment_id"] == "TEST-EXP"


def test_run_phase05_baselines_never_loads_test_and_produces_all_outputs(tmp_path: Path) -> None:
    _, _, data_dir = _make_engineered_splits(tmp_path, n=80)
    cfg = load_baseline_config()
    # Keep unit test fast: smaller RF tree count in test config copy only
    test_cfg = {**cfg, "models": [dict(m) for m in cfg["models"]]}
    for m in test_cfg["models"]:
        if m["family"] == "random_forest":
            m["params"] = {**m["params"], "n_estimators": 10, "n_jobs": 1}

    out = run_phase05_baselines(
        test_cfg,
        data_dir=data_dir,
        models_dir=tmp_path / "models",
        figures_dir=tmp_path / "figures",
        experiments_csv=tmp_path / "phase_05_experiments.csv",
        comparison_dir=tmp_path / "comparison",
        metrics_dir=tmp_path / "metrics",
        run_cv=True,
    )

    assert out["test_set_loaded_or_evaluated"] is False
    assert out["experiments_count"] == 8
    assert len(out["saved_figures"]) == 8
    assert (tmp_path / "phase_05_experiments.csv").is_file()
    assert (tmp_path / "comparison" / "phase_05_validation_comparison.csv").is_file()
    assert (tmp_path / "metrics" / "phase_05_cv_results.csv").is_file()

    # Verify saved model rejects missing/forbidden columns rather than leaking silently
    rf_model, rf_meta = load_model_bundle(tmp_path / "models" / "P05-07-rf-baseline.joblib")
    assert rf_meta["test_set_touched"] is False
    assert set(rf_meta["feature_names_input"]).issuperset(PRIMARY_FEATURE_COLUMNS)
    assert "SEX" not in rf_meta["feature_names_input"]
    assert "ID" not in rf_meta["feature_names_input"]
    assert isinstance(rf_model, Pipeline)
