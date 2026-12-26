"""Phase 08 unit & integration tests for fairness audit (controlled fixtures)."""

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
from src.evaluation.metrics import compute_classification_metrics
from src.explainability.explainer import sha256_file
from src.fairness.audit import (
    compute_fairness_disparities,
    compute_group_metrics,
    wilson_ci,
)
from src.fairness.run import run_phase08_fairness_audit, verify_split_fairness_alignment
from src.features.feature_definitions import ALL_MODEL_FEATURE_COLUMNS


def test_wilson_ci_and_group_fairness_exact_values_and_absent_codes() -> None:
    lo0, hi0 = wilson_ci(0, 0)
    assert lo0 is None and hi0 is None
    lo, hi = wilson_ci(5, 10)
    assert 0.0 <= float(lo or 0.0) < 0.5 < float(hi or 1.0) <= 1.0

    # Controlled 10-row cohort; intentionally omit EDUCATION=0 and 6, keep EDUCATION=4 small
    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 1, 0, 0])
    y_prob = np.array([0.8, 0.2, 0.7, 0.1, 0.6, 0.1, 0.2, 0.9, 0.4, 0.1])
    demo = pd.DataFrame(
        {
            "SEX": [1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
            "EDUCATION": [1, 1, 2, 2, 2, 2, 3, 3, 4, 5],
            "MARRIAGE": [1, 1, 1, 2, 2, 2, 2, 2, 3, 3],
            "AGE": [25, 35, 45, 55, 65, 22, 32, 42, 52, 62],
        }
    )

    gdf = compute_group_metrics(
        y_true,
        y_prob,
        demo,
        threshold=0.5,
        split_name="unit",
        min_n=4,
        min_pos=1,
        min_neg=1,
    )

    # Absent EDUCATION=0 is preserved explicitly with n=0 and absent_in_split=True
    edu0 = gdf.loc[(gdf["attribute"] == "EDUCATION") & (gdf["group"].str.startswith("0:"))].iloc[0]
    assert int(edu0["n"]) == 0
    assert bool(edu0["absent_in_split"]) is True
    assert bool(edu0["small_sample_flag"]) is True

    # Exact SEX=1 stats: y=[1,1,0,0], pred=[1,0,1,0] -> TP=1, FN=1, FP=1, TN=1
    sex1 = gdf.loc[(gdf["attribute"] == "SEX") & (gdf["group"] == "1: Male")].iloc[0]
    assert int(sex1["tp"]) == 1 and int(sex1["fn"]) == 1
    assert int(sex1["fp"]) == 1 and int(sex1["tn"]) == 1
    assert sex1["recall_tpr"] == pytest.approx(0.5)
    assert sex1["fpr"] == pytest.approx(0.5)
    assert sex1["fnr"] == pytest.approx(0.5)

    # Exact SEX=2 stats: y=[1,0,0,1,0,0], pred=[1,0,0,1,0,0] -> TP=2, FN=0, FP=0, TN=4
    sex2 = gdf.loc[(gdf["attribute"] == "SEX") & (gdf["group"] == "2: Female")].iloc[0]
    assert sex2["recall_tpr"] == pytest.approx(1.0)
    assert sex2["fpr"] == pytest.approx(0.0)
    assert sex2["predicted_default_rate"] == pytest.approx(2 / 6, abs=1e-5)

    disp = compute_fairness_disparities(gdf)
    sex_d = disp.loc[disp["attribute"] == "SEX"].iloc[0]
    assert sex_d["demographic_parity_diff"] == pytest.approx(0.5 - 2 / 6, abs=1e-5)
    assert sex_d["demographic_parity_ratio"] == pytest.approx((2 / 6) / 0.5, abs=1e-5)
    assert sex_d["equal_opportunity_diff"] == pytest.approx(0.5, abs=1e-5)
    assert sex_d["fpr_diff"] == pytest.approx(0.5, abs=1e-5)
    assert sex_d["fnr_diff"] == pytest.approx(0.5, abs=1e-5)
    assert sex_d["equalized_odds_max_diff"] == pytest.approx(0.5, abs=1e-5)

    # Only EDUCATION=2 meets min_n=4 (still <2 powered groups -> disparity spans remain NA)
    edu_d = disp.loc[disp["attribute"] == "EDUCATION"].iloc[0]
    assert int(edu_d["n_powered_groups"]) == 1
    assert pd.isna(edu_d["demographic_parity_diff"])


def test_verify_alignment_detects_mismatch(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    val_csv = tmp_path / "validated.csv"
    df = pd.DataFrame(
        {
            "ID": [10, 20],
            "SEX": [1, 2],
            "EDUCATION": [1, 2],
            "MARRIAGE": [1, 2],
            "AGE": [30, 40],
            TARGET_COLUMN: [0, 1],
        }
    )
    df.to_csv(val_csv, index=False)
    (data_dir / "split_manifest.json").write_text(
        json.dumps({"record_ids": {"test": [10, 20]}}), encoding="utf-8"
    )
    df[["SEX", "EDUCATION", "MARRIAGE", "AGE"]].to_csv(data_dir / "fairness_test.csv", index=False)
    df[[TARGET_COLUMN]].to_csv(data_dir / "y_test.csv", index=False)
    verify_split_fairness_alignment("test", data_dir=data_dir, validated_csv_path=val_csv)

    # Shuffle fairness_test.csv -> must raise ValueError
    df.iloc[[1, 0]][["SEX", "EDUCATION", "MARRIAGE", "AGE"]].to_csv(
        data_dir / "fairness_test.csv", index=False
    )
    with pytest.raises(ValueError, match="misaligned"):
        verify_split_fairness_alignment("test", data_dir=data_dir, validated_csv_path=val_csv)


def test_run_phase08_fairness_preserves_frozen_bundle_and_metrics(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n = 120
    cols = list(ALL_MODEL_FEATURE_COLUMNS)
    X = pd.DataFrame({c: rng.normal(size=n) for c in cols}, columns=cols)
    y = pd.Series((X["PAY_0"] > 0).astype(int), name=TARGET_COLUMN)
    fair = pd.DataFrame(
        {
            "SEX": rng.choice([1, 2], size=n),
            "EDUCATION": rng.choice([1, 2, 3, 4], size=n),
            "MARRIAGE": rng.choice([1, 2, 3], size=n),
            "AGE": rng.integers(21, 70, size=n),
        }
    )
    pay_cols = list(PAY_STATUS_COLUMNS)
    num_cols = [c for c in cols if c not in pay_cols]
    pre = ColumnTransformer(
        [
            ("pay_status", SimpleImputer(strategy="most_frequent"), pay_cols),
            ("numeric_unscaled", SimpleImputer(strategy="median"), num_cols),
        ]
    )
    clf = RandomForestClassifier(n_estimators=8, random_state=1)
    pipe = Pipeline([("preprocessor", pre), ("classifier", clf)])
    pipe.fit(X, y)

    final_dir = tmp_path / "final"
    data_dir = tmp_path / "data"
    rep_dir = tmp_path / "reports"
    vis_dir = tmp_path / "vis"
    final_dir.mkdir()
    data_dir.mkdir()

    model_path = final_dir / "final_credit_scoring_pipeline.joblib"
    joblib.dump(pipe, model_path)
    sha = sha256_file(model_path)
    (final_dir / "final_model_config.json").write_text(
        json.dumps(
            {
                "frozen": True,
                "selected_threshold": 0.29,
                "artifact_filename": model_path.name,
                "artifact_sha256": sha,
            }
        ),
        encoding="utf-8",
    )
    (final_dir / "final_model_metadata.json").write_text("{}", encoding="utf-8")
    (final_dir / "final_feature_schema.json").write_text(
        json.dumps({"feature_names_ordered": cols}), encoding="utf-8"
    )
    (final_dir / "test_evaluation_lock.json").write_text('{"locked": true}', encoding="utf-8")

    for sp in ("test", "validation"):
        X.to_csv(data_dir / f"X_{sp}.csv", index=False)
        y.to_frame().to_csv(data_dir / f"y_{sp}.csv", index=False)
        fair.to_csv(data_dir / f"fairness_{sp}.csv", index=False)

    probs = pipe.predict_proba(X)[:, 1]
    ref_m = compute_classification_metrics(y, probs, threshold=0.29)
    p07_path = tmp_path / "p07_metrics.json"
    p07_path.write_text(json.dumps({"test_metrics_at_frozen_threshold": ref_m}), encoding="utf-8")
    p07_sha_before = sha256_file(p07_path)

    res = run_phase08_fairness_audit(
        final_dir=final_dir,
        data_dir=data_dir,
        report_dir=rep_dir,
        vis_dir=vis_dir,
        phase07_metrics_path=p07_path,
        verify_manifest=False,
    )
    assert res["threshold"] == 0.29
    assert res["test_reproduced_exact"] is True
    assert sha256_file(model_path) == sha
    assert sha256_file(p07_path) == p07_sha_before
    assert Path(res["metrics_path"]).is_file()
    assert Path(res["disparity_path"]).is_file()
    assert len(res["saved_figures"]) == 7
