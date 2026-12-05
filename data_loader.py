"""Safe dataset loading, schema validation, and IBM Telco dataset download utilities."""

from __future__ import annotations

import argparse
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd

import config
from utils.helpers import map_column_names

IBM_TELCO_CHURN_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/plotly/datasets/master/telco-customer-churn-by-IBM.csv",
]


class DatasetLoadError(Exception):
    """Raised when a dataset cannot be loaded or fails critical validation."""


def download_telco_dataset(dest_path: Path | None = None, timeout: int = 20) -> Path:
    """Download the public IBM Telco Customer Churn CSV dataset to disk."""
    target = Path(dest_path) if dest_path else config.DEFAULT_RAW_DATA_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    last_error: Exception | None = None
    for url in IBM_TELCO_CHURN_URLS:
        try:
            with urlopen(url, timeout=timeout) as response:
                content = response.read()
            # Sanity check that the downloaded file is valid CSV with expected columns
            sample_df = pd.read_csv(BytesIO(content), nrows=5)
            if "customerID" not in sample_df.columns or "Churn" not in sample_df.columns:
                raise DatasetLoadError(f"Downloaded content from {url} does not match expected Telco schema.")
            target.write_bytes(content)
            return target
        except (URLError, TimeoutError, ValueError, DatasetLoadError) as exc:
            last_error = exc

    raise DatasetLoadError(
        "Unable to download the IBM Telco Customer Churn dataset automatically. "
        f"See {config.RAW_DATA_DIR / 'DOWNLOAD_INSTRUCTIONS.md'} for manual download steps. "
        f"Last error: {last_error}"
    )


def load_csv_safe(source: str | Path | BytesIO | StringIO) -> pd.DataFrame:
    """Load a CSV file or file-like buffer safely with encoding fallback."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DatasetLoadError(
                f"Dataset file not found at '{path}'. Place the IBM Telco CSV in "
                f"'{config.DEFAULT_RAW_DATA_PATH}' or upload a compatible CSV."
            )
        if path.stat().st_size == 0:
            raise DatasetLoadError(f"Dataset file '{path}' is empty.")

        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                df = pd.read_csv(path, encoding=encoding)
                if df.empty:
                    raise DatasetLoadError(f"Dataset file '{path}' contains zero rows.")
                return df
            except UnicodeDecodeError:
                continue
            except pd.errors.ParserError as exc:
                raise DatasetLoadError(f"Invalid CSV format in '{path}': {exc}") from exc
        raise DatasetLoadError(f"Could not decode '{path}' using UTF-8 or Latin-1.")

    # File-like object (e.g. Streamlit UploadedFile)
    try:
        raw_bytes = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        if isinstance(raw_bytes, str):
            text = raw_bytes
            df = pd.read_csv(StringIO(text))
        else:
            if not raw_bytes:
                raise DatasetLoadError("Uploaded CSV file is empty.")
            df = None
            for encoding in ("utf-8", "utf-8-sig", "latin-1"):
                try:
                    df = pd.read_csv(BytesIO(raw_bytes), encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                raise DatasetLoadError("Could not decode uploaded CSV using UTF-8 or Latin-1.")
        if df.empty:
            raise DatasetLoadError("Uploaded CSV contains zero data rows.")
        return df
    except DatasetLoadError:
        raise
    except Exception as exc:
        raise DatasetLoadError(f"Failed to parse uploaded CSV: {exc}") from exc


def validate_and_standardize_df(
    df: pd.DataFrame,
    require_target: bool = False,
) -> tuple[bool, list[str], list[str], pd.DataFrame]:
    """Standardize column names and validate required schema fields.

    Returns:
        (is_valid, errors, warnings, standardized_df)
    """
    errors: list[str] = []
    warnings: list[str] = []

    if df is None or df.empty:
        return False, ["Dataset is empty."], warnings, pd.DataFrame()

    standardized_df, rename_map = map_column_names(df)

    # Track any renamed columns for transparency
    changed_names = {k: v for k, v in rename_map.items() if k != v}
    if changed_names:
        warnings.append(f"Mapped columns automatically: {changed_names}")

    # Generate customerID if missing on uploaded prediction data
    if config.ID_COLUMN not in standardized_df.columns:
        standardized_df[config.ID_COLUMN] = [
            f"CUST-{idx + 1:05d}" for idx in range(len(standardized_df))
        ]
        warnings.append(
            f"Column '{config.ID_COLUMN}' was missing; generated sequential placeholder IDs."
        )

    missing_features = [
        col for col in config.REQUIRED_FEATURE_COLUMNS if col not in standardized_df.columns
    ]
    if missing_features:
        errors.append(
            "Missing required feature columns: " + ", ".join(missing_features)
        )

    if require_target and config.TARGET_COLUMN not in standardized_df.columns:
        errors.append(f"Missing required target column '{config.TARGET_COLUMN}'.")

    # Validate numeric columns can at least partially parse
    for num_col in ["tenure", "MonthlyCharges"]:
        if num_col in standardized_df.columns:
            coerced = pd.to_numeric(standardized_df[num_col], errors="coerce")
            invalid_count = int(coerced.isna().sum() - standardized_df[num_col].isna().sum())
            if invalid_count > 0:
                if invalid_count == len(standardized_df):
                    errors.append(f"Column '{num_col}' contains no valid numeric values.")
                else:
                    warnings.append(
                        f"Column '{num_col}' had {invalid_count} non-numeric value(s) coerced to missing."
                    )

    is_valid = len(errors) == 0
    return is_valid, errors, warnings, standardized_df


def load_raw_data(
    filepath: str | Path | None = None,
    require_target: bool = True,
    auto_download: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """Load, validate, and standardize the raw dataset."""
    path = Path(filepath) if filepath else config.DEFAULT_RAW_DATA_PATH
    if not path.exists() and auto_download:
        download_telco_dataset(path)

    raw_df = load_csv_safe(path)
    is_valid, errors, warnings, standardized_df = validate_and_standardize_df(
        raw_df, require_target=require_target
    )
    if not is_valid:
        raise DatasetLoadError(" | ".join(errors))
    return standardized_df, warnings


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Return quick metadata summary for a loaded DataFrame."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Telco Churn Dataset Loader")
    parser.add_argument("--download", action="store_true", help="Download IBM Telco Churn dataset")
    args = parser.parse_args()
    if args.download:
        saved_path = download_telco_dataset()
        print(f"Dataset downloaded successfully to: {saved_path}")
