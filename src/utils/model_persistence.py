"""Joblib persistence for complete preprocessing-plus-classifier pipelines & metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline


def save_model_bundle(
    pipeline: Pipeline,
    *,
    artifact_dir: Path,
    experiment_id: str,
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    """Save a full fitted ``Pipeline`` via Joblib alongside a JSON metadata manifest."""
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Only complete sklearn Pipeline objects may be persisted.")
    if "preprocessor" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
        raise ValueError(
            "Pipeline must contain both 'preprocessor' and 'classifier' steps; "
            "refusing to save a bare estimator."
        )

    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{experiment_id}.joblib"
    meta_path = out_dir / f"{experiment_id}.metadata.json"

    joblib.dump(pipeline, model_path, compress=3)
    full_meta = {
        **metadata,
        "experiment_id": experiment_id,
        "artifact_filename": model_path.name,
        "artifact_size_bytes": int(model_path.stat().st_size),
    }
    meta_path.write_text(json.dumps(full_meta, indent=2) + "\n", encoding="utf-8")
    return model_path, meta_path


def load_model_bundle(model_path: Path) -> tuple[Pipeline, dict[str, Any]]:
    """Load a persisted Pipeline and its paired metadata JSON manifest."""
    m_path = Path(model_path)
    if not m_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {m_path}")
    meta_path = m_path.with_name(f"{m_path.stem}.metadata.json")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata manifest not found: {meta_path}")

    pipeline = joblib.load(m_path)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Loaded artifact is not an sklearn Pipeline: {type(pipeline).__name__}")
    metadata: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    return pipeline, metadata
