"""Signal validation, cleaning, normalization, and sliding-window preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import medfilt


@dataclass
class ValidationReport:
    total_rows: int
    valid_rows: int
    missing_timestamps: int
    missing_power_values: int
    negative_power_values: int
    outlier_count: int
    sampling_interval_sec: float
    has_ground_truth: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "missing_timestamps": self.missing_timestamps,
            "missing_power_values": self.missing_power_values,
            "negative_power_values": self.negative_power_values,
            "outlier_count": self.outlier_count,
            "sampling_interval_sec": round(self.sampling_interval_sec, 2),
            "has_ground_truth": self.has_ground_truth,
        }


def validate_and_clean(
    df: pd.DataFrame,
    missing_strategy: Literal["interpolate", "drop", "zero"] = "interpolate",
    max_power_w: float = 25000.0,
) -> Tuple[pd.DataFrame, ValidationReport]:
    """Validate timestamps & power readings, handle missing/invalid records, and sort."""
    work = df.copy()
    total_rows = len(work)

    missing_ts = int(work["timestamp"].isna().sum())
    work = work.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    missing_power = int(work["aggregate_power_w"].isna().sum())
    negative_power = int((work["aggregate_power_w"] < 0).sum())
    outlier_count = int((work["aggregate_power_w"] > max_power_w).sum())

    # Replace negative values with NaN before applying strategy
    work.loc[work["aggregate_power_w"] < 0, "aggregate_power_w"] = np.nan
    work.loc[work["aggregate_power_w"] > max_power_w, "aggregate_power_w"] = max_power_w

    numeric_cols = [c for c in work.columns if c != "timestamp" and pd.api.types.is_numeric_dtype(work[c])]
    if missing_strategy == "drop":
        work = work.dropna(subset=["aggregate_power_w"]).reset_index(drop=True)
    elif missing_strategy == "zero":
        work[numeric_cols] = work[numeric_cols].fillna(0.0)
    else:
        work[numeric_cols] = work[numeric_cols].interpolate(method="linear", limit_direction="both").fillna(0.0)

    if len(work) >= 2:
        diffs = work["timestamp"].diff().dropna().dt.total_seconds()
        sampling_sec = float(diffs.median()) if len(diffs) > 0 else 300.0
    else:
        sampling_sec = 300.0

    has_gt = any(c.startswith("gt_") for c in work.columns)
    report = ValidationReport(
        total_rows=total_rows,
        valid_rows=len(work),
        missing_timestamps=missing_ts,
        missing_power_values=missing_power,
        negative_power_values=negative_power,
        outlier_count=outlier_count,
        sampling_interval_sec=max(1.0, sampling_sec),
        has_ground_truth=has_gt,
    )
    return work, report


def normalize_signal(
    values: np.ndarray,
    method: Literal["minmax", "zscore"] = "zscore",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Normalize a 1D signal using MinMax or Z-score normalization."""
    arr = np.asarray(values, dtype=np.float32)
    if method == "minmax":
        vmin = float(np.min(arr)) if arr.size else 0.0
        vmax = float(np.max(arr)) if arr.size else 1.0
        denom = max(vmax - vmin, 1e-6)
        normed = (arr - vmin) / denom
        return normed, {"method": 0.0, "min": vmin, "max": vmax}

    mean = float(np.mean(arr)) if arr.size else 0.0
    std = float(np.std(arr)) if arr.size else 1.0
    std = max(std, 1e-6)
    normed = (arr - mean) / std
    return normed, {"method": 1.0, "mean": mean, "std": std}


def create_sliding_windows(
    signal: np.ndarray,
    window_size: int = 59,
    denoise_kernel: Optional[int] = 3,
) -> np.ndarray:
    """Create centered sliding windows of shape (N, window_size) with edge padding.

    Supports window sizes such as 59 and 99 samples (or any positive odd integer).
    """
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer >= 3 (e.g., 59 or 99).")

    arr = np.asarray(signal, dtype=np.float32)
    if denoise_kernel and denoise_kernel >= 3 and denoise_kernel % 2 == 1 and arr.size >= denoise_kernel:
        arr = medfilt(arr, kernel_size=denoise_kernel).astype(np.float32)

    pad = window_size // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    windows = sliding_window_view(padded, window_shape=window_size)
    return np.ascontiguousarray(windows, dtype=np.float32)
