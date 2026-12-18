"""Load, validate, and split transaction data."""

from pathlib import Path

import numpy as np
import pandas as pd

TIME_COLUMN = "Time"
LABEL_COLUMN = "Class"
FEATURE_COLUMNS = [*(f"V{index}" for index in range(1, 29)), "Amount"]
REQUIRED_COLUMNS = [TIME_COLUMN, *FEATURE_COLUMNS, LABEL_COLUMN]


class DataError(ValueError):
    """The input cannot be used for the requested experiment."""


def load_transactions(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path)
    except FileNotFoundError as error:
        raise DataError(
            f"Data file not found at {path}. Download creditcard.csv from Kaggle "
            "and place it at the requested path."
        ) from error
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise DataError(f"Could not read CSV at {path}: {error}") from error

    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    unexpected = sorted(set(frame.columns) - set(REQUIRED_COLUMNS))
    if missing or unexpected or not isinstance(frame.index, pd.RangeIndex):
        details = []
        if missing:
            details.append(f"missing columns: {', '.join(missing)}")
        if unexpected:
            details.append(f"unexpected columns: {', '.join(unexpected)}")
        if not isinstance(frame.index, pd.RangeIndex):
            details.append("extra fields in transaction rows")
        raise DataError(f"Invalid CSV schema ({'; '.join(details)}).")
    if frame.empty:
        raise DataError("The CSV contains no transactions.")

    missing_values = frame.isna().any()
    if missing_values.any():
        columns = ", ".join(missing_values.index[missing_values])
        raise DataError(f"Missing values in CSV columns: {columns}.")

    labels = pd.to_numeric(frame[LABEL_COLUMN], errors="coerce")
    if pd.api.types.is_bool_dtype(labels) or not labels.isin([0, 1]).all():
        raise DataError("Invalid Class labels. Use 0 for normal and 1 for fraud.")
    frame[LABEL_COLUMN] = labels.astype("int8")

    for column in [TIME_COLUMN, *FEATURE_COLUMNS]:
        values = pd.to_numeric(frame[column], errors="coerce")
        if pd.api.types.is_bool_dtype(values) or not np.isfinite(values).all():
            raise DataError(f"Column {column} must contain only finite numbers.")
        frame[column] = values

    return frame[REQUIRED_COLUMNS]


def chronological_split(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ordered = frame.sort_values(TIME_COLUMN, kind="stable").reset_index(drop=True)
    times = ordered[TIME_COLUMN].to_numpy()
    boundaries = np.flatnonzero(times[:-1] != times[1:]) + 1
    if len(boundaries) < 2:
        raise DataError("Need at least three distinct Time values for chronological splitting.")

    # Leave at least one whole timestamp group for each later split.
    train_candidates = boundaries[:-1]
    train_target = 0.6 * len(ordered)
    train_end = train_candidates[np.abs(train_candidates - train_target).argmin()]
    validation_candidates = boundaries[boundaries > train_end]
    validation_target = 0.8 * len(ordered)
    validation_end = validation_candidates[
        np.abs(validation_candidates - validation_target).argmin()
    ]
    splits = {
        "train": ordered.iloc[:train_end],
        "validation": ordered.iloc[train_end:validation_end],
        "test": ordered.iloc[validation_end:],
    }
    for name, split in splits.items():
        positives = int(split[LABEL_COLUMN].sum())
        if positives in (0, len(split)):
            raise DataError(
                f"The {name} split has {len(split)} transactions and {positives} frauds. "
                "Each chronological split must contain both normal and fraudulent transactions."
            )
    return splits


def summarize_transactions(frame: pd.DataFrame) -> dict[str, int | float]:
    positives = int(frame[LABEL_COLUMN].sum())
    return {
        "transactions": len(frame),
        "frauds": positives,
        "fraud_rate": positives / len(frame),
    }


def summarize_splits(splits: dict[str, pd.DataFrame]) -> dict[str, dict[str, int | float]]:
    return {
        name: {
            **summarize_transactions(split),
            "time_start": split[TIME_COLUMN].iloc[0].item(),
            "time_end": split[TIME_COLUMN].iloc[-1].item(),
        }
        for name, split in splits.items()
    }
