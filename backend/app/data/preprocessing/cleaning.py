"""Time-series cleaning, outlier handling, unit conversion, and noise estimation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


@dataclass
class CleaningResult:
    """Holds cleaned DataFrame (original-scale) and transformation audit log."""

    dataframe: pd.DataFrame
    transformations: List[str] = field(default_factory=list)
    noise_estimate_watts: Optional[float] = None
    quality_flag_counts: Dict[str, int] = field(default_factory=dict)


def convert_power_units(df: pd.DataFrame, columns: List[str], source_unit: str = "watts") -> pd.DataFrame:
    """Convert power columns from kw/mw to watts."""
    unit = source_unit.lower().strip()
    factor = 1.0
    if unit in {"kw", "kilowatt", "kilowatts"}:
        factor = 1000.0
    elif unit in {"mw", "milliwatt", "milliwatts"}:
        factor = 0.001
    elif unit not in {"w", "watt", "watts"}:
        raise ValueError(f"Unsupported power unit: {source_unit}")

    if factor == 1.0:
        return df
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = out[col] * factor
    return out


def estimate_signal_noise_watts(series: pd.Series) -> Optional[float]:
    """Estimate high-frequency noise std using robust MAD of first differences."""
    vals = series.dropna().to_numpy(dtype=np.float64)
    if len(vals) < 10:
        return None
    diffs = np.diff(vals)
    mad = float(np.median(np.abs(diffs - np.median(diffs))))
    # For Gaussian noise N(0, sigma^2), diff has std = sqrt(2)*sigma, MAD = 0.6745 * std
    sigma = (mad / 0.6745) / np.sqrt(2.0)
    return round(float(sigma), 4)


def clean_nilm_dataframe(
    df: pd.DataFrame,
    power_columns: List[str],
    source_unit: str = "watts",
    max_ffill_steps: int = 3,
    max_physical_watts: float = 25000.0,
    enable_smoothing: bool = False,
    savgol_window: int = 5,
) -> CleaningResult:
    """Clean electrical time-series without destroying switching transients by default."""
    transformations: List[str] = []
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
    transformations.append("Sorted timestamps ascending and removed exact duplicates.")

    if source_unit.lower() not in {"w", "watt", "watts"}:
        work = convert_power_units(work, power_columns, source_unit=source_unit)
        transformations.append(f"Converted power units from {source_unit} to watts.")

    work["quality_flag"] = "ok"
    neg_total = 0
    outlier_total = 0
    missing_filled = 0

    for col in power_columns:
        if col not in work.columns:
            continue
        work[col] = pd.to_numeric(work[col], errors="coerce")

        # Flag and null out negative active power
        neg_mask = work[col] < 0
        if neg_mask.any():
            neg_total += int(neg_mask.sum())
            work.loc[neg_mask, "quality_flag"] = "negative_corrected"
            work.loc[neg_mask, col] = np.nan

        # Flag extreme physical outliers
        outlier_mask = work[col] > max_physical_watts
        if outlier_mask.any():
            outlier_total += int(outlier_mask.sum())
            work.loc[outlier_mask, "quality_flag"] = "outlier_clipped"
            work.loc[outlier_mask, col] = max_physical_watts

        # Fill short gaps via forward fill + linear interpolation, then 0.0 for remaining
        na_before = int(work[col].isna().sum())
        if na_before > 0:
            work[col] = work[col].ffill(limit=max_ffill_steps).interpolate(
                method="linear", limit=max_ffill_steps, limit_area="inside"
            )
            remaining_na = int(work[col].isna().sum())
            if remaining_na > 0:
                work.loc[work[col].isna(), "quality_flag"] = "gap_filled_zero"
                work[col] = work[col].fillna(0.0)
            missing_filled += na_before

    if neg_total > 0:
        transformations.append(f"Corrected {neg_total} negative power samples.")
    if outlier_total > 0:
        transformations.append(f"Clipped {outlier_total} readings exceeding {max_physical_watts} W.")
    if missing_filled > 0:
        transformations.append(f"Imputed {missing_filled} missing values (ffill/linear limit={max_ffill_steps}, else 0.0).")

    noise_est = (
        estimate_signal_noise_watts(work["aggregate_active_power"])
        if "aggregate_active_power" in work.columns
        else None
    )

    if enable_smoothing:
        # Preserve original cleaned signal before optional smoothing
        for col in power_columns:
            if col in work.columns and len(work) >= savgol_window:
                work[f"{col}_raw_clean"] = work[col].copy()
                win = savgol_window if savgol_window % 2 == 1 else savgol_window + 1
                work[col] = np.clip(savgol_filter(work[col].to_numpy(dtype=np.float64), win, 2), 0.0, None)
        transformations.append(f"Applied Savitzky-Golay smoothing (window={savgol_window}, polyorder=2).")

    flag_counts = {str(k): int(v) for k, v in work["quality_flag"].value_counts().items()}
    return CleaningResult(
        dataframe=work,
        transformations=transformations,
        noise_estimate_watts=noise_est,
        quality_flag_counts=flag_counts,
    )
