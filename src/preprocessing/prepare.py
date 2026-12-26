"""End-to-end Phase 04 preparation runner: split, engineer, validate, export, smoke-check.

Run with:
    python -m src.preprocessing.prepare
"""

from __future__ import annotations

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

from src.config import (
    PROCESSED_CSV_PATH,
    PROJECT_ROOT,
    RAW_CSV_PATH,
    REPORTS_DIR,
    TARGET_COLUMN,
)
from src.data.acquisition import compute_sha256, load_raw_dataset
from src.data.validation import validate_dataset
from src.features.feature_definitions import (
    ALL_MODEL_FEATURE_COLUMNS,
    CLIPPED_RATIO_COLUMNS,
    ENGINEERED_FEATURE_COLUMNS,
    FEATURE_ENGINEERING_SPECS,
    GUARDED_RATIO_COLUMNS,
    build_feature_classification_table,
    build_processed_feature_dictionary,
)
from src.features.feature_engineering import engineer_features
from src.features.feature_validation import validate_feature_matrix, validate_transformed_array
from src.preprocessing.pipelines import (
    build_logreg_preprocessing_pipeline,
    build_tree_preprocessing_pipeline,
    extract_output_feature_names,
)
from src.preprocessing.splitting import compute_split_diagnostics, stratified_train_val_test_split

CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "preprocessing.json"
PHASE_04_OUTPUT_DIR: Path = PROJECT_ROOT / "data" / "processed" / "phase_04"
FEATURE_CLASSIFICATION_CSV: Path = REPORTS_DIR / "phase_04_feature_classification.csv"
PROCESSED_DICTIONARY_CSV: Path = REPORTS_DIR / "phase_04_processed_feature_dictionary.csv"


def load_preprocessing_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Load preprocessing settings from JSON configuration."""
    data: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    return data


def _verify_and_load_source(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, str]]:
    raw_path = PROJECT_ROOT / config["input_raw_csv"]
    val_path = PROJECT_ROOT / config["input_validated_csv"]

    raw_sha = compute_sha256(raw_path)
    if raw_sha != config["expected_raw_sha256"].upper():
        raise ValueError(
            f"Raw CSV SHA-256 mismatch! Expected {config['expected_raw_sha256']}, got {raw_sha}."
        )
    val_sha = compute_sha256(val_path)
    if val_sha != config["expected_validated_sha256"].upper():
        raise ValueError(
            f"Validated CSV SHA-256 mismatch! Expected {config['expected_validated_sha256']}, "
            f"got {val_sha}."
        )

    raw_df = load_raw_dataset(raw_path, expected_sha256=raw_sha, rename_columns=False)
    df = pd.read_csv(val_path)
    if not np.array_equal(raw_df.to_numpy(), df.to_numpy()):
        raise ValueError("Validated CSV cells do not match raw CSV exactly!")

    report = validate_dataset(df)
    if not report.is_valid:
        raise ValueError(f"Source validation failed with {report.error_count} error(s).")

    return df, {"raw_sha256": raw_sha, "validated_sha256": val_sha}


def run_phase04_preparation(
    df: pd.DataFrame,
    *,
    config: dict[str, Any],
    output_dir: Path = PHASE_04_OUTPUT_DIR,
    reports_dir: Path = REPORTS_DIR,
    source_checksums: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Execute stratified split, stateless engineering, validation, exports, and pipe check."""
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    split_cfg = config["split"]
    seed = int(config["random_state"])

    # 1. Split BEFORE any data-dependent fitting or feature selection
    split = stratified_train_val_test_split(
        df,
        train_size=float(split_cfg["train_size"]),
        validation_size=float(split_cfg["validation_size"]),
        test_size=float(split_cfg["test_size"]),
        random_state=seed,
    )
    split_diag = compute_split_diagnostics(split)

    # 2. Stateless, row-wise feature engineering (identical rule across all splits)
    X_train_eng = engineer_features(split.X_train, include_engineered=True)
    X_val_eng = engineer_features(split.X_validation, include_engineered=True)
    X_test_eng = engineer_features(split.X_test, include_engineered=True)

    val_checks = {
        "train": validate_feature_matrix(
            X_train_eng, expect_engineered=True, expected_rows=len(split.y_train)
        ),
        "validation": validate_feature_matrix(
            X_val_eng, expect_engineered=True, expected_rows=len(split.y_validation)
        ),
        "test": validate_feature_matrix(
            X_test_eng, expect_engineered=True, expected_rows=len(split.y_test)
        ),
    }

    # 3. Smoke-verify Config A (LogReg) & Config B (Tree) fitted STRICTLY on X_train_eng
    upper_q = float(
        config["pipelines"]["logistic_regression"]["ratio_upper_clip_quantile_train_only"]
    )
    lr_pipe = build_logreg_preprocessing_pipeline(
        include_engineered=True, upper_clip_quantile=upper_q, from_raw_19=False
    )
    lr_pipe.fit(X_train_eng)
    lr_tr = lr_pipe.transform(X_train_eng)
    lr_va = lr_pipe.transform(X_val_eng)
    lr_te = lr_pipe.transform(X_test_eng)
    lr_names = extract_output_feature_names(lr_pipe)
    lr_check = {
        "train": validate_transformed_array(
            lr_tr, expected_rows=len(X_train_eng), expected_cols=len(lr_names)
        ),
        "validation": validate_transformed_array(
            lr_va, expected_rows=len(X_val_eng), expected_cols=len(lr_names)
        ),
        "test": validate_transformed_array(
            lr_te, expected_rows=len(X_test_eng), expected_cols=len(lr_names)
        ),
    }
    clipper = (
        lr_pipe.named_steps["preprocessor"]
        .named_transformers_["clipped_ratios"]
        .named_steps["train_clipper"]
    )
    learned_clip_bounds = {
        col: {
            "lower": round(float(lo), 6),
            "upper": round(float(hi), 6),
        }
        for col, lo, hi in zip(
            CLIPPED_RATIO_COLUMNS, clipper.lower_bounds_, clipper.upper_bounds_, strict=True
        )
    }

    tree_pipe = build_tree_preprocessing_pipeline(
        include_engineered=True, pay_encoding="ordinal_int", from_raw_19=False
    )
    tree_pipe.fit(X_train_eng)
    tr_tr = tree_pipe.transform(X_train_eng)
    tr_va = tree_pipe.transform(X_val_eng)
    tr_te = tree_pipe.transform(X_test_eng)
    tree_names = extract_output_feature_names(tree_pipe)
    tree_check = {
        "train": validate_transformed_array(
            tr_tr, expected_rows=len(X_train_eng), expected_cols=len(tree_names)
        ),
        "validation": validate_transformed_array(
            tr_va, expected_rows=len(X_val_eng), expected_cols=len(tree_names)
        ),
        "test": validate_transformed_array(
            tr_te, expected_rows=len(X_test_eng), expected_cols=len(tree_names)
        ),
    }

    # Also verify raw-19 end-to-end pipelines produce identical output widths
    lr_raw_pipe = build_logreg_preprocessing_pipeline(
        include_engineered=True, upper_clip_quantile=upper_q, from_raw_19=True
    )
    lr_raw_pipe.fit(split.X_train)
    assert np.allclose(lr_raw_pipe.transform(split.X_validation), lr_va)

    # 4. Save processed split datasets (unfitted, unscaled, aligned row-by-row)
    X_train_eng.to_csv(output_dir / "X_train.csv", index=False)
    X_val_eng.to_csv(output_dir / "X_validation.csv", index=False)
    X_test_eng.to_csv(output_dir / "X_test.csv", index=False)

    split.y_train.to_frame(name=TARGET_COLUMN).to_csv(output_dir / "y_train.csv", index=False)
    split.y_validation.to_frame(name=TARGET_COLUMN).to_csv(
        output_dir / "y_validation.csv", index=False
    )
    split.y_test.to_frame(name=TARGET_COLUMN).to_csv(output_dir / "y_test.csv", index=False)

    split.fairness_train.to_csv(output_dir / "fairness_train.csv", index=False)
    split.fairness_validation.to_csv(output_dir / "fairness_validation.csv", index=False)
    split.fairness_test.to_csv(output_dir / "fairness_test.csv", index=False)

    # 5. Export classification & processed dictionary reports
    class_df = build_feature_classification_table(df)
    dict_df = build_processed_feature_dictionary()
    class_df.to_csv(reports_dir / FEATURE_CLASSIFICATION_CSV.name, index=False)
    dict_df.to_csv(reports_dir / PROCESSED_DICTIONARY_CSV.name, index=False)

    # 6. Persist split manifest, feature metadata, and preprocessing metadata
    split_manifest = {
        "phase": "04",
        "created_at_utc": datetime.now(tz=UTC).isoformat(),
        "random_state": seed,
        "split_proportions": split_cfg,
        "quarantine_policy": (
            "test split is quarantined strictly for single final evaluation in Phase 05+; "
            "do not inspect or fit on X_test / y_test during model selection or tuning."
        ),
        "diagnostics": split_diag,
        "record_ids": {
            "train": [int(i) for i in split.id_train.tolist()],
            "validation": [int(i) for i in split.id_validation.tolist()],
            "test": [int(i) for i in split.id_test.tolist()],
        },
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2) + "\n", encoding="utf-8"
    )

    feature_metadata = {
        "raw_primary_count": 19,
        "engineered_count": len(ENGINEERED_FEATURE_COLUMNS),
        "total_model_feature_count": len(ALL_MODEL_FEATURE_COLUMNS),
        "model_feature_names": list(ALL_MODEL_FEATURE_COLUMNS),
        "engineered_feature_names": list(ENGINEERED_FEATURE_COLUMNS),
        "guarded_ratio_columns": list(GUARDED_RATIO_COLUMNS),
        "rejected_candidates": [s.name for s in FEATURE_ENGINEERING_SPECS if not s.retained],
        "nan_counts_after_stateless_engineering": {
            "train": val_checks["train"]["nan_counts_by_column"],
            "validation": val_checks["validation"]["nan_counts_by_column"],
            "test": val_checks["test"]["nan_counts_by_column"],
        },
    }
    (output_dir / "feature_metadata.json").write_text(
        json.dumps(feature_metadata, indent=2) + "\n", encoding="utf-8"
    )

    preprocessing_metadata = {
        "phase": "04",
        "created_at_utc": datetime.now(tz=UTC).isoformat(),
        "models_trained": False,
        "fitted_pipelines_saved": False,
        "random_state": seed,
        "config_snapshot": config,
        "source_checksums": source_checksums or {},
        "package_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "pipeline_smoke_verification_train_only_fit": {
            "config_a_logreg": {
                "transformed_feature_count": len(lr_names),
                "output_feature_names": lr_names,
                "learned_train_only_clip_bounds": learned_clip_bounds,
                "checks": lr_check,
                "end_to_end_raw19_matches_exported_43": True,
            },
            "config_b_tree_ordinal": {
                "transformed_feature_count": len(tree_names),
                "output_feature_names": tree_names,
                "checks": tree_check,
            },
        },
        "output_files": [
            "X_train.csv",
            "X_validation.csv",
            "X_test.csv",
            "y_train.csv",
            "y_validation.csv",
            "y_test.csv",
            "fairness_train.csv",
            "fairness_validation.csv",
            "fairness_test.csv",
            "split_manifest.json",
            "feature_metadata.json",
            "preprocessing_metadata.json",
        ],
    }
    (output_dir / "preprocessing_metadata.json").write_text(
        json.dumps(preprocessing_metadata, indent=2) + "\n", encoding="utf-8"
    )
    return preprocessing_metadata


if __name__ == "__main__":
    cfg = load_preprocessing_config(CONFIG_PATH)
    source_df, checksums = _verify_and_load_source(cfg)
    meta = run_phase04_preparation(source_df, config=cfg, source_checksums=checksums)
    lr_n = meta["pipeline_smoke_verification_train_only_fit"]["config_a_logreg"][
        "transformed_feature_count"
    ]
    tr_n = meta["pipeline_smoke_verification_train_only_fit"]["config_b_tree_ordinal"][
        "transformed_feature_count"
    ]
    print(f"Phase 04 complete | raw={RAW_CSV_PATH.name} validated={PROCESSED_CSV_PATH.name}")
    print(f"Output dir: {PHASE_04_OUTPUT_DIR}")
    print(f"Config A (LogReg) transformed cols: {lr_n} | Config B (Tree) cols: {tr_n}")
