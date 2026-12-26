"""Evaluation metrics and model-comparison plotting utilities."""

from src.evaluation.metrics import compute_classification_metrics, validate_probabilities
from src.evaluation.model_comparison import (
    build_comparison_table,
    generate_phase05_figures,
)

__all__ = [
    "build_comparison_table",
    "compute_classification_metrics",
    "generate_phase05_figures",
    "validate_probabilities",
]
