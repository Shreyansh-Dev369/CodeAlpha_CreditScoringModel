"""Phase 04 stateless feature engineering, definitions, and validation."""

from src.features.feature_definitions import (
    ALL_MODEL_FEATURE_COLUMNS,
    CLIPPED_RATIO_COLUMNS,
    ENGINEERED_FEATURE_COLUMNS,
    FEATURE_ENGINEERING_SPECS,
    FORBIDDEN_MODEL_COLUMNS,
    GUARDED_RATIO_COLUMNS,
    PAY_CATEGORICAL_COLUMNS,
    SKEWED_MONETARY_COLUMNS,
    STANDARD_NUMERIC_COLUMNS,
    FeatureSpec,
    build_feature_classification_table,
    build_processed_feature_dictionary,
)
from src.features.feature_engineering import CreditFeatureEngineer, engineer_features
from src.features.feature_validation import validate_feature_matrix, validate_transformed_array

__all__ = [
    "ALL_MODEL_FEATURE_COLUMNS",
    "CLIPPED_RATIO_COLUMNS",
    "CreditFeatureEngineer",
    "ENGINEERED_FEATURE_COLUMNS",
    "FEATURE_ENGINEERING_SPECS",
    "FORBIDDEN_MODEL_COLUMNS",
    "FeatureSpec",
    "GUARDED_RATIO_COLUMNS",
    "PAY_CATEGORICAL_COLUMNS",
    "SKEWED_MONETARY_COLUMNS",
    "STANDARD_NUMERIC_COLUMNS",
    "build_feature_classification_table",
    "build_processed_feature_dictionary",
    "engineer_features",
    "validate_feature_matrix",
    "validate_transformed_array",
]
