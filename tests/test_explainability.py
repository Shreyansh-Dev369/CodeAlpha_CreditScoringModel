"""Phase 08 unit & integration tests for explainability (controlled fixtures)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from src.config import PAY_STATUS_COLUMNS, TARGET_COLUMN
from src.explainability.explainer import (
    FEATURE_GROUPS,
    compute_global_importances,
    compute_grouped_permutation_importance,
    compute_saabas_contributions,
    extract_canonical_feature_names,
    select_local_explanation_cases,
    sha256_file,
)
from src.explainability.run import run_phase08_explainability
from src.features.feature_definitions import ALL_MODEL_FEATURE_COLUMNS


def _make_synthetic_bundle(
    tmp_path: Path, n_total: int = 160, seed: int = 7
) -> tuple[Path, Path, Pipeline, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    cols = list(ALL_MODEL_FEATURE_COLUMNS)
    data = {c: rng.normal(0.0, 1.0, size=n_total) for c in cols}
    data["PAY_0"] = rng.choice([-1, 0, 1, 2], size=n_total).astype(float)
    X_all = pd.DataFrame(data, columns=cols)
    logits = (
        1.2 * X_all["PAY_0"]
        + 0.7 * X_all["num_delayed_months"]
        + rng.normal(0, 1.8, n_total)
    )
    y_all = pd.Series((logits > np.median(logits)).astype(int), name=TARGET_COLUMN)
    X_fit, X_val = X_all.iloc[:80].reset_index(drop=True), X_all.iloc[80:].reset_index(drop=True)
    y_fit, y_val = y_all.iloc[:80].reset_index(drop=True), y_all.iloc[80:].reset_index(drop=True)

    # Fit a tiny unscaled RF pipeline matching Phase 07 structure
    pay_cols = list(PAY_STATUS_COLUMNS)
    num_cols = [c for c in cols if c not in pay_cols]
    pre = ColumnTransformer(
        [
            ("pay_status", SimpleImputer(strategy="most_frequent"), pay_cols),
            ("numeric_unscaled", SimpleImputer(strategy="median"), num_cols),
        ]
    )
    clf = RandomForestClassifier(n_estimators=12, max_depth=3, random_state=seed, n_jobs=1)
    pipe = Pipeline([("preprocessor", pre), ("classifier", clf)])
    pipe.fit(X_fit, y_fit)

    final_dir = tmp_path / "final"
    data_dir = tmp_path / "data"
    final_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    artifact_path = final_dir / "final_credit_scoring_pipeline.joblib"
    joblib.dump(pipe, artifact_path)
    sha = sha256_file(artifact_path)

    (final_dir / "final_model_config.json").write_text(
        json.dumps(
            {
                "frozen": True,
                "selected_experiment_id": "SYN-RF",
                "calibration_method": "none_raw",
                "selected_threshold": 0.45,
                "artifact_filename": artifact_path.name,
                "artifact_sha256": sha,
            }
        ),
        encoding="utf-8",
    )
    (final_dir / "final_model_metadata.json").write_text(
        json.dumps({"model_version": "0.0.1"}), encoding="utf-8"
    )
    (final_dir / "final_feature_schema.json").write_text(
        json.dumps({"feature_names_ordered": cols}), encoding="utf-8"
    )
    X_val.to_csv(data_dir / "X_validation.csv", index=False)
    y_val.to_frame().to_csv(data_dir / "y_validation.csv", index=False)
    # Intentionally DO NOT create X_test.csv to prove explainability never loads it
    return final_dir, data_dir, pipe, X_val, y_val


def test_saabas_additivity_feature_alignment_and_reproducibility(tmp_path: Path) -> None:
    _final_dir, _data_dir, pipe, X_val, y_val = _make_synthetic_bundle(tmp_path)
    canonical = extract_canonical_feature_names(pipe)
    assert len(canonical) == len(ALL_MODEL_FEATURE_COLUMNS)
    assert set(canonical) == set(ALL_MODEL_FEATURE_COLUMNS)

    base1, c1, err1 = compute_saabas_contributions(pipe, X_val)
    base2, c2, err2 = compute_saabas_contributions(pipe, X_val)
    assert err1 < 1e-10
    assert err2 < 1e-10
    assert base1 == pytest.approx(base2)
    pd.testing.assert_frame_equal(c1, c2)

    fi1 = compute_global_importances(pipe, X_val, y_val, c1, n_repeats=3, random_state=42)
    fi2 = compute_global_importances(pipe, X_val, y_val, c2, n_repeats=3, random_state=42)
    pd.testing.assert_frame_equal(fi1, fi2)
    assert set(fi1["feature"]) == set(ALL_MODEL_FEATURE_COLUMNS)
    assert fi1["perm_pr_auc_rank"].iloc[0] == 1

    grouped = compute_grouped_permutation_importance(
        pipe, X_val, y_val, n_repeats=2, random_state=7
    )
    assert len(grouped) == len(FEATURE_GROUPS)
    assert grouped["n_features"].sum() == len(ALL_MODEL_FEATURE_COLUMNS)

    probs = pipe.predict_proba(X_val)[:, 1]
    cases = select_local_explanation_cases(X_val, y_val, probs, c1, base1, threshold=0.45)
    assert len(cases) >= 4
    for case in cases:
        assert case["additivity_error"] < 1e-10
        assert case["predicted_class"] == int(case["predicted_probability"] >= 0.45)
        assert case["anonymized_row_ref"].startswith("VAL-IDX-")


def test_run_phase08_explainability_never_reads_test_and_writes_outputs(tmp_path: Path) -> None:
    final_dir, data_dir, _pipe, _X_val, _y_val = _make_synthetic_bundle(tmp_path)
    art_dir = tmp_path / "artifacts"
    vis_dir = tmp_path / "vis"
    res = run_phase08_explainability(
        final_dir=final_dir,
        data_dir=data_dir,
        artifacts_dir=art_dir,
        vis_dir=vis_dir,
        n_repeats=2,
        random_state=42,
    )
    assert res["validation"]["test_set_accessed"] is False
    assert res["validation"]["additivity_passed"] is True
    for p in res["saved_artifacts"] + res["saved_figures"]:
        assert Path(p).is_file()
    assert (art_dir / "feature_importance.csv").is_file()
    assert (art_dir / "explanation_outputs" / "local_explanations.json").is_file()
