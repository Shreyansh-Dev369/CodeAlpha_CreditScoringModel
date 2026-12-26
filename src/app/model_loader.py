"""Safe, integrity-checked, cached loading of the frozen Phase 07 model bundle."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from src.app.config import FINAL_MODEL_DIR
from src.features.feature_definitions import ALL_MODEL_FEATURE_COLUMNS, FORBIDDEN_MODEL_COLUMNS

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when the frozen model bundle is missing, corrupt, or incompatible."""


@dataclass(frozen=True)
class ModelBundle:
    """Verified, immutable runtime bundle loaded from Phase 07 artifacts."""

    pipeline: Pipeline
    model_version: str
    experiment_id: str
    model_name: str
    calibration_method: str
    threshold: float
    feature_names: tuple[str, ...]
    raw_primary_names: tuple[str, ...]
    artifact_sha256: str
    config: dict[str, Any]
    metadata: dict[str, Any]


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ModelLoadError(f"Required {label} configuration is unavailable.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to parse %s: %s", label, type(exc).__name__)
        raise ModelLoadError(f"Required {label} configuration could not be parsed.") from exc
    if not isinstance(data, dict):
        raise ModelLoadError(f"Required {label} configuration has invalid format.")
    return data


def load_frozen_model_bundle(final_dir: Path = FINAL_MODEL_DIR) -> ModelBundle:
    """Load and verify the frozen Phase 07 pipeline, schema, metadata, and threshold."""
    cfg = _read_json(final_dir / "final_model_config.json", "model")
    meta = _read_json(final_dir / "final_model_metadata.json", "metadata")
    schema = _read_json(final_dir / "final_feature_schema.json", "feature schema")
    thr_cfg = _read_json(final_dir / "final_threshold_config.json", "threshold")

    if cfg.get("frozen") is not True:
        raise ModelLoadError("Loaded model configuration is not marked frozen.")

    artifact_name = cfg.get("artifact_filename")
    if (
        not isinstance(artifact_name, str)
        or not artifact_name
        or "/" in artifact_name
        or "\\" in artifact_name
        or ".." in artifact_name
        or Path(artifact_name).name != artifact_name
    ):
        raise ModelLoadError("Invalid artifact filename in model configuration.")

    model_path = final_dir / artifact_name
    if not model_path.is_file():
        raise ModelLoadError("Frozen model artifact file is missing.")

    expected_sha = str(cfg.get("artifact_sha256", "")).upper()
    actual_sha = _compute_sha256(model_path)
    if not expected_sha or actual_sha != expected_sha:
        logger.warning("Model artifact SHA-256 verification failed.")
        raise ModelLoadError("Frozen model artifact failed integrity verification.")

    try:
        pipeline = joblib.load(model_path)
    except Exception as exc:
        logger.warning("Model deserialization failed: %s", type(exc).__name__)
        raise ModelLoadError("Frozen model artifact could not be loaded.") from exc

    if not isinstance(pipeline, Pipeline) or not hasattr(pipeline, "predict_proba"):
        raise ModelLoadError("Loaded artifact is not a valid probabilistic Scikit-learn Pipeline.")
    if "preprocessor" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
        raise ModelLoadError("Loaded pipeline is missing required preprocessor or classifier step.")

    threshold_raw = thr_cfg.get("selected_threshold", cfg.get("selected_threshold"))
    if not isinstance(threshold_raw, (int, float)) or isinstance(threshold_raw, bool):
        raise ModelLoadError("Frozen threshold configuration is invalid.")
    threshold = float(threshold_raw)
    if not (0.0 < threshold < 1.0):
        raise ModelLoadError("Frozen classification threshold must lie strictly between 0 and 1.")

    cfg_thr = cfg.get("selected_threshold")
    if isinstance(cfg_thr, (int, float)) and abs(float(cfg_thr) - threshold) > 1e-9:
        raise ModelLoadError("Threshold mismatch between model config and threshold config.")

    feature_names = tuple(str(c) for c in schema.get("feature_names_ordered", ()))
    raw_primary = tuple(str(c) for c in schema.get("raw_primary_columns_19", ()))
    if feature_names != tuple(ALL_MODEL_FEATURE_COLUMNS):
        raise ModelLoadError("Model feature schema does not match Phase 04 feature contract.")
    if set(feature_names) & set(FORBIDDEN_MODEL_COLUMNS):
        raise ModelLoadError("Model feature schema contains forbidden demographic or ID columns.")

    return ModelBundle(
        pipeline=pipeline,
        model_version=str(cfg.get("model_version", meta.get("model_version", "unknown"))),
        experiment_id=str(cfg.get("selected_experiment_id", "unknown")),
        model_name=str(cfg.get("model_name", "RandomForest")),
        calibration_method=str(cfg.get("calibration_method", "none_raw")),
        threshold=threshold,
        feature_names=feature_names,
        raw_primary_names=raw_primary,
        artifact_sha256=actual_sha,
        config=cfg,
        metadata=meta,
    )


def get_cached_model_bundle() -> ModelBundle:
    """Return a Streamlit-cached singleton of the frozen Phase 07 model bundle."""
    import streamlit as st

    @st.cache_resource(show_spinner=False)
    def _load() -> ModelBundle:
        return load_frozen_model_bundle(FINAL_MODEL_DIR)

    return _load()
