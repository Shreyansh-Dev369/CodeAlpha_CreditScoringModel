"""Phase 09 tests for safe frozen model loading and metadata verification."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
from src.app.model_loader import ModelLoadError, load_frozen_model_bundle


def test_load_frozen_model_bundle_succeeds_and_verifies_metadata() -> None:
    bundle = load_frozen_model_bundle()
    assert bundle.model_version == "1.0.0"
    assert bundle.experiment_id == "P06-05-rf-opt-unweighted"
    assert bundle.calibration_method == "none_raw"
    assert bundle.threshold == pytest.approx(0.29)
    assert len(bundle.feature_names) == 43
    assert len(bundle.raw_primary_names) == 19
    for forbidden in ("ID", "SEX", "EDUCATION", "MARRIAGE", "AGE", "default_payment_next_month"):
        assert forbidden not in bundle.feature_names


def test_missing_artifact_raises_model_load_error(tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="unavailable"):
        load_frozen_model_bundle(final_dir=tmp_path)


def test_tampered_artifact_sha256_rejected(tmp_path: Path) -> None:
    fake_model = tmp_path / "model.joblib"
    joblib.dump({"not": "a pipeline"}, fake_model)
    (tmp_path / "final_model_config.json").write_text(
        json.dumps(
            {
                "frozen": True,
                "artifact_filename": "model.joblib",
                "artifact_sha256": "0" * 64,
                "selected_threshold": 0.29,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "final_model_metadata.json").write_text("{}", encoding="utf-8")
    (tmp_path / "final_feature_schema.json").write_text("{}", encoding="utf-8")
    (tmp_path / "final_threshold_config.json").write_text(
        json.dumps({"selected_threshold": 0.29}), encoding="utf-8"
    )
    with pytest.raises(ModelLoadError, match="integrity"):
        load_frozen_model_bundle(final_dir=tmp_path)


def test_invalid_non_pipeline_artifact_rejected(tmp_path: Path) -> None:
    import hashlib

    fake_model = tmp_path / "model.joblib"
    joblib.dump({"not": "a pipeline"}, fake_model)
    sha = hashlib.sha256(fake_model.read_bytes()).hexdigest().upper()
    (tmp_path / "final_model_config.json").write_text(
        json.dumps(
            {
                "frozen": True,
                "artifact_filename": "model.joblib",
                "artifact_sha256": sha,
                "selected_threshold": 0.29,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "final_model_metadata.json").write_text("{}", encoding="utf-8")
    (tmp_path / "final_feature_schema.json").write_text("{}", encoding="utf-8")
    (tmp_path / "final_threshold_config.json").write_text(
        json.dumps({"selected_threshold": 0.29}), encoding="utf-8"
    )
    with pytest.raises(ModelLoadError, match="Pipeline"):
        load_frozen_model_bundle(final_dir=tmp_path)


def test_invalid_metadata_non_frozen_traversal_and_threshold_mismatch_rejected(
    tmp_path: Path,
) -> None:
    import hashlib

    # Invalid JSON metadata
    (tmp_path / "final_model_config.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(ModelLoadError, match="parsed"):
        load_frozen_model_bundle(final_dir=tmp_path)

    # Non-frozen config
    (tmp_path / "final_model_config.json").write_text(
        json.dumps({"frozen": False, "artifact_filename": "m.joblib"}), encoding="utf-8"
    )
    (tmp_path / "final_model_metadata.json").write_text("{}", encoding="utf-8")
    (tmp_path / "final_feature_schema.json").write_text("{}", encoding="utf-8")
    (tmp_path / "final_threshold_config.json").write_text(
        json.dumps({"selected_threshold": 0.29}), encoding="utf-8"
    )
    with pytest.raises(ModelLoadError, match="not marked frozen"):
        load_frozen_model_bundle(final_dir=tmp_path)

    # Windows backslash / traversal filename
    (tmp_path / "final_model_config.json").write_text(
        json.dumps({"frozen": True, "artifact_filename": "..\\secret.joblib"}), encoding="utf-8"
    )
    with pytest.raises(ModelLoadError, match="Invalid artifact filename"):
        load_frozen_model_bundle(final_dir=tmp_path)

    # Threshold mismatch between final_model_config.json and final_threshold_config.json
    real_bundle = load_frozen_model_bundle()
    model_path = tmp_path / "valid_pipe.joblib"
    joblib.dump(real_bundle.pipeline, model_path)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest().upper()
    (tmp_path / "final_model_config.json").write_text(
        json.dumps(
            {
                "frozen": True,
                "artifact_filename": "valid_pipe.joblib",
                "artifact_sha256": sha,
                "selected_threshold": 0.50,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "final_feature_schema.json").write_text(
        json.dumps(
            {
                "feature_names_ordered": list(real_bundle.feature_names),
                "raw_primary_columns_19": list(real_bundle.raw_primary_names),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ModelLoadError, match="Threshold mismatch"):
        load_frozen_model_bundle(final_dir=tmp_path)
