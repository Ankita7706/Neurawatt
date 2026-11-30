"""Timestamp alignment utilities for aggregate and appliance-level streams."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd


def align_streams(
    aggregate_df: pd.DataFrame,
    appliance_dfs: Dict[str, pd.DataFrame],
    tolerance_seconds: int = 3,
) -> pd.DataFrame:
    """Align aggregate and per-appliance time series onto a shared UTC timestamp grid."""
    if aggregate_df.empty:
        raise ValueError("Aggregate DataFrame is empty.")

    base = aggregate_df.copy()
    base["timestamp"] = pd.to_datetime(base["timestamp"], utc=True)
    base = base.sort_values("timestamp").drop_duplicates(subset=["timestamp"])

    tol = pd.Timedelta(seconds=tolerance_seconds)
    aligned = base[["timestamp", "aggregate_active_power"]].copy()

    for app_name, app_df in appliance_dfs.items():
        if app_df.empty:
            aligned[app_name] = 0.0
            continue
        sub = app_df.copy()
        sub["timestamp"] = pd.to_datetime(sub["timestamp"], utc=True)
        sub = sub.sort_values("timestamp").drop_duplicates(subset=["timestamp"])
        value_col = app_name if app_name in sub.columns else [c for c in sub.columns if c != "timestamp"][0]
        sub = sub[["timestamp", value_col]].rename(columns={value_col: app_name})
        aligned = pd.merge_asof(
            aligned,
            sub,
            on="timestamp",
            direction="nearest",
            tolerance=tol,
        )
        aligned[app_name] = aligned[app_name].fillna(0.0)

    return aligned.reset_index(drop=True)
