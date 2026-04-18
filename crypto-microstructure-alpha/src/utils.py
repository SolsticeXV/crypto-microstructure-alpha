"""Shared utility functions."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.config import PathConfig


LOGGER_NAME = "crypto_microstructure_alpha"


def setup_logging() -> logging.Logger:
    """Configure and return the project logger."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(LOGGER_NAME)


def ensure_project_directories(paths: PathConfig) -> None:
    """Create data/result directories used by the pipeline."""

    for path in (
        paths.raw_data_dir,
        paths.processed_data_dir,
        paths.charts_dir,
        paths.metrics_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)


def set_random_seed(seed: int) -> None:
    """Set deterministic seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with lower-case snake-like column names."""

    out = df.copy()
    out.columns = (
        out.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    return out


def require_columns(df: pd.DataFrame, columns: Iterable[str], context: str) -> None:
    """Raise a clear error if required columns are missing."""

    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{context} is missing required columns: {missing}")


def seconds_from_frequency(freq: str) -> float:
    """Convert a pandas frequency string such as ``1s`` or ``500ms`` to seconds."""

    seconds = pd.Timedelta(freq).total_seconds()
    if seconds <= 0:
        raise ValueError(f"Frequency must be positive, got {freq!r}")
    return seconds


def seconds_to_periods(seconds: int | float, freq: str) -> int:
    """Convert a time window in seconds to rows at the configured frequency."""

    periods = int(round(float(seconds) / seconds_from_frequency(freq)))
    return max(periods, 1)


def write_json(payload: dict[str, Any], path: Path) -> None:
    """Write JSON with stable indentation."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True, default=_json_default)


def _json_default(value: Any) -> Any:
    """JSON serializer for numpy and pandas scalar types."""

    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)

