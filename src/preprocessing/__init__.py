"""Phase 04 stratified splitting, transformers, pipelines, and preparation runner."""

from src.preprocessing.pipelines import (
    build_logreg_preprocessing_pipeline,
    build_tree_preprocessing_pipeline,
    extract_output_feature_names,
)
from src.preprocessing.splitting import (
    DatasetSplit,
    compute_split_diagnostics,
    stratified_train_val_test_split,
)
from src.preprocessing.transformers import SignedLog1pTransformer, TrainQuantileClipper

__all__ = [
    "DatasetSplit",
    "SignedLog1pTransformer",
    "TrainQuantileClipper",
    "build_logreg_preprocessing_pipeline",
    "build_tree_preprocessing_pipeline",
    "compute_split_diagnostics",
    "extract_output_feature_names",
    "stratified_train_val_test_split",
]
