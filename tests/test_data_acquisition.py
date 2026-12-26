"""Offline unit tests for src.data.acquisition."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
from src.config import RAW_COLUMNS, SEMANTIC_COLUMNS
from src.data.acquisition import (
    AcquisitionMetadata,
    compute_sha256,
    download_official_dataset,
    load_raw_dataset,
    save_acquisition_metadata,
    verify_file_checksum,
)


def _make_raw_df() -> pd.DataFrame:
    rows = [
        [
            1,
            20000,
            2,
            2,
            1,
            24,
            2,
            2,
            -1,
            -1,
            -2,
            -2,
            3913,
            3102,
            689,
            0,
            0,
            0,
            0,
            689,
            0,
            0,
            0,
            0,
            1,
        ],
        [
            2,
            90000,
            1,
            1,
            2,
            34,
            0,
            0,
            0,
            0,
            0,
            0,
            29239,
            14027,
            13559,
            14331,
            14948,
            15549,
            1518,
            1500,
            1000,
            1000,
            1000,
            5000,
            0,
        ],
    ]
    return pd.DataFrame(rows, columns=list(RAW_COLUMNS))


def test_compute_and_verify_sha256(tmp_path: Path) -> None:
    target = tmp_path / "sample.bin"
    payload = b"credit-scoring-checksum-test"
    target.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest().upper()

    assert compute_sha256(target) == expected
    assert verify_file_checksum(target, expected) is True
    assert verify_file_checksum(target, expected.lower()) is True
    assert verify_file_checksum(target, "0" * 64) is False


def test_compute_sha256_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="file not found"):
        compute_sha256(tmp_path / "missing.csv")


def test_load_raw_dataset_success_and_rename(tmp_path: Path) -> None:
    csv_path = tmp_path / "raw.csv"
    _make_raw_df().to_csv(csv_path, index=False)
    sha = compute_sha256(csv_path)

    raw = load_raw_dataset(csv_path, expected_sha256=sha, rename_columns=False)
    assert tuple(raw.columns) == RAW_COLUMNS
    assert raw.shape == (2, 25)

    renamed = load_raw_dataset(csv_path, expected_sha256=sha, rename_columns=True)
    assert tuple(renamed.columns) == SEMANTIC_COLUMNS
    assert renamed["default_payment_next_month"].tolist() == [1, 0]


def test_load_raw_dataset_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_raw_dataset(tmp_path / "nonexistent.csv")


def test_load_raw_dataset_checksum_mismatch(tmp_path: Path) -> None:
    csv_path = tmp_path / "raw.csv"
    _make_raw_df().to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        load_raw_dataset(csv_path, expected_sha256="A" * 64)


def test_load_raw_dataset_empty_csv(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_raw_dataset(empty_file)


def test_download_verifies_existing_and_refuses_corrupt_overwrite(tmp_path: Path) -> None:
    dest = tmp_path / "raw.csv"
    _make_raw_df().to_csv(dest, index=False)
    valid_sha = compute_sha256(dest)

    meta = download_official_dataset(
        url="https://example.invalid/unused.csv",
        destination=dest,
        expected_sha256=valid_sha,
        overwrite=False,
    )
    assert isinstance(meta, AcquisitionMetadata)
    assert meta.status == "verified_existing"
    assert meta.sha256 == valid_sha

    meta_path = save_acquisition_metadata(meta, tmp_path / "meta.json")
    loaded = json.loads(meta_path.read_text(encoding="utf-8"))
    assert loaded["sha256"] == valid_sha

    with pytest.raises(ValueError, match="Refusing to silently overwrite"):
        download_official_dataset(
            url="https://example.invalid/unused.csv",
            destination=dest,
            expected_sha256="F" * 64,
            overwrite=False,
        )
