"""Sliding-window generation and leakage-safe dataset splitting for NILM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class WindowedPartition:
    split: str
    X: np.ndarray  # [N, 1, window_length]
    Y: np.ndarray  # [N, n_appliances, window_length] or [N, n_appliances]
    metadata: List[Dict[str, object]]


def create_windows_from_dataframe(
    df: pd.DataFrame,
    appliance_columns: List[str],
    window_length: int = 99,
    stride: int = 10,
    mode: str = "seq2seq",
    source_dataset: str = "unknown",
    data_origin: str = "synthetic",
    sampling_seconds: int = 6,
    split_name: str = "train",
    noise_profile: str = "low",
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]]]:
    """Generate sliding windows X and Y with per-window metadata."""
    if window_length < 3:
        raise ValueError("window_length must be >= 3.")
    if stride < 1:
        raise ValueError("stride must be >= 1.")
    if len(df) < window_length:
        return (
            np.empty((0, 1, window_length), dtype=np.float32),
            np.empty((0, len(appliance_columns), window_length), dtype=np.float32)
            if mode == "seq2seq"
            else np.empty((0, len(appliance_columns)), dtype=np.float32),
            [],
        )

    agg = df["aggregate_active_power"].to_numpy(dtype=np.float32)
    targets = df[appliance_columns].to_numpy(dtype=np.float32)  # [T, A]
    timestamps = pd.to_datetime(df["timestamp"], utc=True).astype(str).tolist()
    hh_id = str(df["household_id"].iloc[0]) if "household_id" in df.columns else "hh_unknown"

    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    meta_list: List[Dict[str, object]] = []
    mid = window_length // 2

    for start in range(0, len(df) - window_length + 1, stride):
        end = start + window_length
        x_win = agg[start:end][np.newaxis, :]  # [1, W]
        if mode == "seq2point":
            y_win = targets[start + mid, :]  # [A]
        else:
            y_win = targets[start:end, :].T  # [A, W]

        x_list.append(x_win)
        y_list.append(y_win)
        meta_list.append(
            {
                "household_id": hh_id,
                "source_dataset": source_dataset,
                "appliances": appliance_columns,
                "start_timestamp": timestamps[start],
                "end_timestamp": timestamps[end - 1],
                "window_length": window_length,
                "sampling_seconds": sampling_seconds,
                "data_origin": data_origin,
                "split": split_name,
                "noise_profile": noise_profile,
            }
        )

    return np.stack(x_list, axis=0), np.stack(y_list, axis=0), meta_list


def split_dataframe_leakage_safe(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    gap_samples: int = 99,
) -> Dict[str, pd.DataFrame]:
    """Split DataFrame by household when multiple exist, else chronologically with a gap."""
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0, atol=1e-3):
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}.")

    if "household_id" in df.columns and df["household_id"].nunique() >= 3:
        households = sorted(df["household_id"].unique().tolist())
        n_hh = len(households)
        n_train = max(1, int(round(n_hh * train_ratio)))
        n_val = max(1, int(round(n_hh * val_ratio)))
        train_hh = set(households[:n_train])
        val_hh = set(households[n_train : n_train + n_val])
        test_hh = set(households[n_train + n_val :])
        if not test_hh:
            test_hh = {households[-1]}
            val_hh = val_hh - test_hh
        return {
            "train": df[df["household_id"].isin(train_hh)].reset_index(drop=True),
            "validation": df[df["household_id"].isin(val_hh)].reset_index(drop=True),
            "test": df[df["household_id"].isin(test_hh)].reset_index(drop=True),
        }

    # Single-household chronological block split with explicit gap to prevent overlapping window leakage
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    n = len(ordered)
    gap = min(gap_samples, max(0, n // 20))
    t_end = int(n * train_ratio)
    v_start = min(n, t_end + gap)
    v_end = min(n, v_start + int(n * val_ratio))
    te_start = min(n, v_end + gap)

    return {
        "train": ordered.iloc[:t_end].reset_index(drop=True),
        "validation": ordered.iloc[v_start:v_end].reset_index(drop=True),
        "test": ordered.iloc[te_start:].reset_index(drop=True),
    }
