"""Official dataset acquisition, SHA-256 verification, and read-only loading."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.config import (
    DATASET_DOI,
    DATASET_DOI_URL,
    DATASET_LICENSE,
    DATASET_NAME,
    DATASET_OFFICIAL_CSV_URL,
    DATASET_OFFICIAL_PAGE_URL,
    RAW_COLUMNS,
    RAW_CSV_PATH,
    RAW_METADATA_PATH,
    RAW_TO_SEMANTIC_COLUMNS,
    SEMANTIC_COLUMNS,
)

_CHUNK_SIZE = 65_536


@dataclass(frozen=True)
class AcquisitionMetadata:
    """Provenance and integrity record for the raw downloaded dataset."""

    dataset_name: str
    official_page_url: str
    source_url: str
    doi: str
    doi_url: str
    license: str
    retrieved_at_utc: str
    file_format: str
    local_filename: str
    file_size_bytes: int
    sha256: str
    status: str

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def compute_sha256(file_path: Path) -> str:
    """Compute the uppercase SHA-256 hex digest of a file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot compute checksum; file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest().upper()


def verify_file_checksum(file_path: Path, expected_sha256: str) -> bool:
    """Return True if the file's SHA-256 digest matches expected_sha256 (case-insensitive)."""
    actual = compute_sha256(file_path)
    return actual == expected_sha256.strip().upper()


def download_official_dataset(
    url: str = DATASET_OFFICIAL_CSV_URL,
    destination: Path = RAW_CSV_PATH,
    *,
    expected_sha256: str | None = None,
    overwrite: bool = False,
    timeout_seconds: int = 30,
    file_format: str = "CSV",
) -> AcquisitionMetadata:
    """Download the official dataset safely without altering an existing valid raw file."""
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(tz=UTC).isoformat()

    if dest.exists() and not overwrite:
        actual_sha = compute_sha256(dest)
        if expected_sha256 and actual_sha != expected_sha256.strip().upper():
            raise ValueError(
                f"Existing raw file failed SHA-256 check: {dest}. "
                f"Expected {expected_sha256.upper()}, got {actual_sha}. "
                "Refusing to silently overwrite."
            )
        return AcquisitionMetadata(
            dataset_name=DATASET_NAME,
            official_page_url=DATASET_OFFICIAL_PAGE_URL,
            source_url=url,
            doi=DATASET_DOI,
            doi_url=DATASET_DOI_URL,
            license=DATASET_LICENSE,
            retrieved_at_utc=retrieved_at,
            file_format=file_format,
            local_filename=dest.name,
            file_size_bytes=dest.stat().st_size,
            sha256=actual_sha,
            status="verified_existing",
        )

    temp_path = dest.with_suffix(f"{dest.suffix}.part")
    try:
        with urllib.request.urlopen(url, timeout=timeout_seconds) as response:
            status_code = getattr(response, "status", 200)
            if status_code != 200:
                raise RuntimeError(f"Unexpected HTTP status {status_code} downloading {url}")
            with temp_path.open("wb") as handle:
                while chunk := response.read(_CHUNK_SIZE):
                    handle.write(chunk)

        actual_sha = compute_sha256(temp_path)
        if expected_sha256 and actual_sha != expected_sha256.strip().upper():
            raise ValueError(
                f"Downloaded file SHA-256 mismatch for {url}. "
                f"Expected {expected_sha256.upper()}, got {actual_sha}."
            )
        temp_path.replace(dest)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    return AcquisitionMetadata(
        dataset_name=DATASET_NAME,
        official_page_url=DATASET_OFFICIAL_PAGE_URL,
        source_url=url,
        doi=DATASET_DOI,
        doi_url=DATASET_DOI_URL,
        license=DATASET_LICENSE,
        retrieved_at_utc=retrieved_at,
        file_format=file_format,
        local_filename=dest.name,
        file_size_bytes=dest.stat().st_size,
        sha256=actual_sha,
        status="downloaded",
    )


def save_acquisition_metadata(
    metadata: AcquisitionMetadata,
    destination: Path = RAW_METADATA_PATH,
) -> Path:
    """Persist provenance metadata as formatted JSON."""
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(metadata.to_dict(), indent=2) + "\n", encoding="utf-8")
    return dest


def load_raw_dataset(
    file_path: Path = RAW_CSV_PATH,
    *,
    expected_sha256: str | None = None,
    rename_columns: bool = False,
) -> pd.DataFrame:
    """Load the raw CSV without modifying the source file on disk.

    If ``rename_columns=True``, maps official UCI headers (ID, X1..X23, Y) to semantic
    column names. Already-semantic datasets are returned unchanged as a copy.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw dataset file not found: {path}")

    if expected_sha256 is not None and not verify_file_checksum(path, expected_sha256):
        actual = compute_sha256(path)
        raise ValueError(
            f"SHA-256 verification failed for {path}. "
            f"Expected {expected_sha256.upper()}, got {actual}."
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset CSV is empty: {path}") from exc

    if df.empty:
        raise ValueError(f"Dataset CSV contains zero data rows: {path}")

    if rename_columns:
        cols = tuple(df.columns)
        if cols == RAW_COLUMNS:
            return df.rename(columns=RAW_TO_SEMANTIC_COLUMNS).copy()
        if set(cols) == set(RAW_COLUMNS):
            return df.rename(columns=RAW_TO_SEMANTIC_COLUMNS).copy()
        if set(cols) == set(SEMANTIC_COLUMNS):
            return df.copy()
        raise ValueError(
            "Cannot rename columns because headers match neither official UCI raw headers "
            f"({list(RAW_COLUMNS)}) nor semantic headers ({list(SEMANTIC_COLUMNS)}). "
            f"Found: {list(cols)}"
        )

    return df.copy()
