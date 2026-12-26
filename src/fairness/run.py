"""End-to-end Phase 08 fairness audit runner (read-only over frozen Phase 07 bundle)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PROCESSED_CSV_PATH, PROJECT_ROOT, TARGET_COLUMN
from src.evaluation.metrics import compute_classification_metrics, validate_probabilities
from src.explainability.explainer import (
    DEFAULT_DATA_DIR,
    FINAL_MODELS_DIR,
    load_and_verify_frozen_bundle,
    sha256_file,
)
from src.fairness.audit import compute_fairness_disparities, compute_group_metrics
from src.fairness.plots import generate_all_fairness_plots
from src.features.feature_definitions import ALL_MODEL_FEATURE_COLUMNS
from src.features.feature_validation import validate_feature_matrix

DEFAULT_FAIRNESS_REPORT_DIR = PROJECT_ROOT / "reports" / "fairness"
DEFAULT_FAIRNESS_VIS_DIR = PROJECT_ROOT / "visualizations" / "fairness"
PHASE_07_TEST_METRICS_PATH = (
    PROJECT_ROOT / "reports" / "metrics" / "phase_07_final_test_metrics.json"
)


def verify_split_fairness_alignment(
    split_name: str,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    validated_csv_path: Path = PROCESSED_CSV_PATH,
) -> None:
    """Confirm fairness_{split}, X_{split}, and y_{split} match split_manifest record_ids."""
    manifest = json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    rec_ids = manifest["record_ids"][split_name]
    val_df = pd.read_csv(validated_csv_path).set_index("ID")

    expected_demo = val_df.loc[rec_ids, ["SEX", "EDUCATION", "MARRIAGE", "AGE"]].reset_index(
        drop=True
    )
    actual_demo = pd.read_csv(data_dir / f"fairness_{split_name}.csv")
    if not expected_demo.equals(actual_demo):
        raise ValueError(f"fairness_{split_name}.csv misaligned with split_manifest record_ids.")

    expected_y = val_df.loc[rec_ids, TARGET_COLUMN].reset_index(drop=True)
    actual_y = pd.read_csv(data_dir / f"y_{split_name}.csv")[TARGET_COLUMN]
    if not expected_y.equals(actual_y):
        raise ValueError(f"y_{split_name}.csv misaligned with split_manifest record_ids.")


def run_phase08_fairness_audit(
    *,
    final_dir: Path = FINAL_MODELS_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    report_dir: Path = DEFAULT_FAIRNESS_REPORT_DIR,
    vis_dir: Path = DEFAULT_FAIRNESS_VIS_DIR,
    phase07_metrics_path: Path = PHASE_07_TEST_METRICS_PATH,
    verify_manifest: bool = True,
) -> dict[str, Any]:
    """Audit group fairness on frozen test & validation predictions without modifying Phase 07."""
    lock_path = final_dir / "test_evaluation_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(
            "Phase 07 test_evaluation_lock.json missing; run Phase 07 before fairness auditing."
        )

    pipeline, final_cfg, _meta, _schema = load_and_verify_frozen_bundle(final_dir=final_dir)
    model_path = final_dir / str(final_cfg["artifact_filename"])
    model_sha_before = sha256_file(model_path)
    p07_sha_before = sha256_file(phase07_metrics_path)
    threshold = float(final_cfg["selected_threshold"])
    p07_metrics = json.loads(phase07_metrics_path.read_text(encoding="utf-8"))

    all_group_frames: list[pd.DataFrame] = []
    overall_test_info: dict[str, float] = {}

    for split_name in ("test", "validation"):
        if verify_manifest:
            verify_split_fairness_alignment(split_name, data_dir=data_dir)
        X_sp = pd.read_csv(data_dir / f"X_{split_name}.csv")
        y_sp = pd.read_csv(data_dir / f"y_{split_name}.csv")[TARGET_COLUMN].astype(int)
        fair_sp = pd.read_csv(data_dir / f"fairness_{split_name}.csv")

        validate_feature_matrix(X_sp, expect_engineered=True, expected_rows=len(y_sp))
        if list(X_sp.columns) != list(ALL_MODEL_FEATURE_COLUMNS):
            raise ValueError(f"X_{split_name} column schema mismatch against frozen features.")

        probs = validate_probabilities(pipeline.predict_proba(X_sp)[:, 1], expected_len=len(y_sp))
        overall = compute_classification_metrics(y_sp, probs, threshold=threshold)

        if split_name == "test":
            # Confirm read-only reproduction of locked Phase 07 test metrics (zero drift)
            ref = p07_metrics["test_metrics_at_frozen_threshold"]
            for key in ("tn", "fp", "fn", "tp"):
                if int(overall[key]) != int(ref[key]):
                    raise AssertionError(
                        f"Frozen test confusion count mismatch for {key}: "
                        f"{overall[key]} != {ref[key]}"
                    )
            for key in ("roc_auc", "pr_auc", "f1", "recall", "precision", "brier_score"):
                if abs(float(overall[key]) - float(ref[key])) > 1e-5:
                    raise AssertionError(
                        f"Frozen test metric mismatch for {key}: {overall[key]} != {ref[key]}"
                    )
            overall_test_info = {
                "prevalence": float(y_sp.mean()),
                "recall": float(overall["recall"]),
                "fpr": float(overall["fp"]) / float(overall["tn"] + overall["fp"]),
                "fnr": float(overall["fn"]) / float(overall["tp"] + overall["fn"]),
            }

        gdf = compute_group_metrics(
            y_sp, probs, fair_sp, threshold=threshold, split_name=split_name
        )
        all_group_frames.append(gdf)

    metrics_df = pd.concat(all_group_frames, ignore_index=True)
    disparity_df = compute_fairness_disparities(metrics_df)

    report_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = report_dir / "fairness_metrics.csv"
    disparity_path = report_dir / "fairness_disparity_summary.csv"
    metrics_df.to_csv(metrics_path, index=False)
    disparity_df.to_csv(disparity_path, index=False)

    figs = generate_all_fairness_plots(
        metrics_df, disparity_df, vis_dir, overall_test=overall_test_info
    )

    # Confirm zero mutation of Phase 07 model artifact and metrics file
    if sha256_file(model_path) != model_sha_before:
        raise RuntimeError("Frozen model artifact checksum changed during fairness audit!")
    if sha256_file(phase07_metrics_path) != p07_sha_before:
        raise RuntimeError("Phase 07 test metrics file changed during fairness audit!")

    return {
        "threshold": threshold,
        "test_reproduced_exact": True,
        "metrics_rows": int(len(metrics_df)),
        "disparity_rows": int(len(disparity_df)),
        "metrics_path": str(metrics_path),
        "disparity_path": str(disparity_path),
        "saved_figures": [str(p) for p in figs],
        "disparity_test": disparity_df.loc[disparity_df["split"] == "test"].to_dict(
            orient="records"
        ),
    }


if __name__ == "__main__":
    res = run_phase08_fairness_audit()
    exact = res["test_reproduced_exact"]
    print(
        f"FAIRNESS OK | threshold={res['threshold']} | exact_p07_repro={exact}"
        f" | metrics_rows={res['metrics_rows']} | figs={len(res['saved_figures'])}"
    )
    for row in res["disparity_test"]:
        if row["grouping_type"] in ("raw", "banded_raw"):
            print(
                f"  TEST {row['attribute']}: DPD={row['demographic_parity_diff']} "
                f"DPR={row['demographic_parity_ratio']} EOD={row['equal_opportunity_diff']} "
                f"FPRd={row['fpr_diff']} FNRd={row['fnr_diff']} "
                f"EOdds={row['equalized_odds_max_diff']}"
            )
