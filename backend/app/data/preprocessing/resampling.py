"""Configurable time-series resampling for NILM signals."""

from __future__ import annotations

from typing import List

import pandas as pd


def resample_nilm_dataframe(
    df: pd.DataFrame,
    sampling_seconds: int = 6,
    power_columns: List[str] | None = None,
    max_ffill_steps: int = 2,
) -> pd.DataFrame:
    """Resample NILM time series to a uniform interval in seconds."""
    if df.empty:
        raise ValueError("Cannot resample an empty DataFrame.")
    if sampling_seconds <= 0:
        raise ValueError("sampling_seconds must be positive.")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.set_index("timestamp").sort_index()

    numeric_cols = (
        [c for c in power_columns if c in work.columns]
        if power_columns
        else work.select_dtypes(include=["number"]).columns.tolist()
    )
    resampled = work[numeric_cols].resample(f"{sampling_seconds}s").mean()
    resampled = resampled.ffill(limit=max_ffill_steps).fillna(0.0)

    if "household_id" in work.columns:
        hh_val = str(work["household_id"].iloc[0])
        resampled["household_id"] = hh_val

    return resampled.reset_index()
