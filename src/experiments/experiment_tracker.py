"""Structured CSV experiment tracker for Phase 05+ baseline modeling."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


class ExperimentTracker:
    """Append-safe, in-memory-collected structured CSV experiment recorder."""

    def __init__(self, output_csv: Path) -> None:
        self.output_csv = Path(output_csv)
        self._records: list[dict[str, Any]] = []

    def log_result(
        self,
        *,
        experiment_id: str,
        model_name: str,
        model_config: dict[str, Any],
        preprocessing_config: str,
        random_state: int,
        training_duration_s: float,
        split_name: str,
        metrics: dict[str, Any],
        complexity: dict[str, Any] | None = None,
        notes: str = "",
        warnings_list: list[str] | None = None,
    ) -> None:
        record: dict[str, Any] = {
            "experiment_id": experiment_id,
            "model_name": model_name,
            "model_config_json": json.dumps(model_config, sort_keys=True),
            "preprocessing_config": preprocessing_config,
            "random_state": random_state,
            "training_duration_s": round(float(training_duration_s), 4),
            "dataset_split": split_name,
            "threshold": metrics["threshold"],
            "n_samples": metrics["n_samples"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "specificity": metrics["specificity"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "mcc": metrics["mcc"],
            "brier_score": metrics["brier_score"],
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
            "predicted_positive_count": metrics["predicted_positive_count"],
            "predicted_positive_rate": metrics["predicted_positive_rate"],
            "complexity_json": json.dumps(complexity or {}, sort_keys=True),
            "date_utc": datetime.now(tz=UTC).isoformat(),
            "notes": notes,
            "warnings": " | ".join(warnings_list or []),
        }
        self._records.append(record)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._records)

    def save(self) -> Path:
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe()
        df.to_csv(self.output_csv, index=False)
        return self.output_csv
