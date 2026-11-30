"""Timestamp parsing, alignment, and sampling interval utilities."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable, Optional

import numpy as np
import pandas as pd


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def parse_timestamp_series(values: Iterable[object]) -> pd.DatetimeIndex:
    """Parse mixed timestamp formats (epoch seconds, epoch ms, ISO strings) to UTC."""
    series = pd.Series(list(values))
    if series.empty:
        return pd.DatetimeIndex([], tz="UTC")

    if pd.api.types.is_numeric_dtype(series):
        median_val = float(series.dropna().median()) if not series.dropna().empty else 0.0
        unit = "ms" if median_val > 1e12 else "s"
        dt = pd.to_datetime(series, unit=unit, utc=True, errors="coerce")
        return pd.DatetimeIndex(dt)

    # Try numeric conversion first in case stringified epochs were supplied
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.9:
        median_val = float(numeric.dropna().median())
        unit = "ms" if median_val > 1e12 else "s"
        dt = pd.to_datetime(numeric, unit=unit, utc=True, errors="coerce")
        return pd.DatetimeIndex(dt)

    dt = pd.to_datetime(series, utc=True, errors="coerce")
    return pd.DatetimeIndex(dt)


def infer_sampling_seconds(timestamps: pd.DatetimeIndex) -> Optional[float]:
    """Infer the median sampling interval in seconds from sorted timestamps."""
    if len(timestamps) < 2:
        return None
    diffs = np.diff(timestamps.asi8) / 1e9
    positive_diffs = diffs[diffs > 0]
    if len(positive_diffs) == 0:
        return None
    return float(np.median(positive_diffs))
