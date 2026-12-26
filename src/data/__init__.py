"""Dataset acquisition, validation, and audit utilities."""

from src.data.acquisition import (
    AcquisitionMetadata,
    compute_sha256,
    download_official_dataset,
    load_raw_dataset,
    save_acquisition_metadata,
    verify_file_checksum,
)
from src.data.validation import (
    FeatureGroups,
    ValidationIssue,
    ValidationReport,
    split_feature_groups,
    validate_dataset,
)

__all__ = [
    "AcquisitionMetadata",
    "FeatureGroups",
    "ValidationIssue",
    "ValidationReport",
    "compute_sha256",
    "download_official_dataset",
    "load_raw_dataset",
    "save_acquisition_metadata",
    "split_feature_groups",
    "validate_dataset",
    "verify_file_checksum",
]
