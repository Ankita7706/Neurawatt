"""Shared tabular normalization and quality inspection for NILM adapters."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.data.adapters.base import IngestionQualityReport
from app.utils.timestamps import infer_sampling_seconds, parse_timestamp_series

KNOWN_META_COLUMNS = {
    "timestamp",
    "time",
    "datetime",
    "date",
    "aggregate_active_power",
    "aggregate_power",
    "mains",
    "aggregate",
    "aggregate_reactive_power",
    "voltage",
    "current",
    "frequency",
    "household_id",
    "source_id",
}

APPLIANCE_SYNONYMS: Dict[str, str] = {
    "fridge": "refrigerator",
    "refrigerator": "refrigerator",
    "ac": "air_conditioner",
    "air_conditioner": "air_conditioner",
    "air_conditioning": "air_conditioner",
    "geyser": "water_heater",
    "water_heater": "water_heater",
    "electric_space_heater": "water_heater",
    "washing_machine": "washing_machine",
    "washer_dryer": "washing_machine",
    "kettle": "electric_kettle",
    "electric_kettle": "electric_kettle",
    "induction": "induction_cooktop",
    "induction_cooktop": "induction_cooktop",
    "stove": "induction_cooktop",
    "fan": "ceiling_fan",
    "ceiling_fan": "ceiling_fan",
    "light": "led_lighting",
    "lighting": "led_lighting",
    "led_lighting": "led_lighting",
    "tv": "television",
    "television": "television",
    "microwave": "microwave",
    "iron": "iron",
    "water_pump": "water_pump",
    "pump": "water_pump",
    "laptop": "laptop_computer",
    "computer": "laptop_computer",
    "laptop_computer": "laptop_computer",
}


def canonicalize_appliance_name(raw_name: str) -> str:
    """Map raw column or channel labels to canonical NEURAWATT appliance names."""
    cleaned = raw_name.strip().lower().replace(" ", "_").replace("-", "_")
    return APPLIANCE_SYNONYMS.get(cleaned, cleaned)


def standardize_nilm_dataframe(
    df: pd.DataFrame,
    timestamp_col: Optional[str] = None,
    aggregate_col: Optional[str] = None,
    appliance_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str], IngestionQualityReport]:
    """Normalize a raw DataFrame into canonical NEURAWATT schema and build a quality report."""
    if df.empty:
        raise ValueError("Input dataset is empty.")

    total_rows = int(len(df))
    warnings: List[str] = []
    cleaning_actions: List[str] = []

    work = df.copy()

    # 1. Locate timestamp column
    ts_candidates = [timestamp_col] if timestamp_col else ["timestamp", "time", "datetime", "date"]
    found_ts = next((c for c in ts_candidates if c and c in work.columns), None)
    if found_ts is None:
        raise ValueError(f"No timestamp column found. Columns present: {list(work.columns)}")

    parsed_ts = parse_timestamp_series(work[found_ts])
    invalid_ts_count = int(parsed_ts.isna().sum())
    if invalid_ts_count > 0:
        warnings.append(f"Found {invalid_ts_count} invalid/unparseable timestamps.")
        cleaning_actions.append("Flagged and dropped rows with unparseable timestamps.")
    work["timestamp"] = parsed_ts
    work = work.dropna(subset=["timestamp"]).copy()

    # 2. Duplicate timestamps
    dup_count = int(work["timestamp"].duplicated().sum())
    if dup_count > 0:
        warnings.append(f"Detected {dup_count} duplicate timestamps.")
        work = work.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="first")
        cleaning_actions.append("Sorted by timestamp and retained first occurrence of duplicate timestamps.")
    else:
        work = work.sort_values("timestamp")

    # 3. Locate aggregate power column
    agg_candidates = [aggregate_col] if aggregate_col else ["aggregate_active_power", "aggregate_power", "mains", "aggregate"]
    found_agg = next((c for c in agg_candidates if c and c in work.columns), None)
    if found_agg is None:
        raise ValueError(f"No aggregate power column found. Columns present: {list(work.columns)}")
    if found_agg != "aggregate_active_power":
        work = work.rename(columns={found_agg: "aggregate_active_power"})
        cleaning_actions.append(f"Mapped aggregate column '{found_agg}' -> 'aggregate_active_power'.")

    # 4. Identify appliance columns
    if appliance_cols is not None:
        raw_app_cols = [c for c in appliance_cols if c in work.columns]
    else:
        raw_app_cols = [c for c in work.columns if c.lower() not in KNOWN_META_COLUMNS and c != found_ts]

    canonical_app_cols: List[str] = []
    rename_map: Dict[str, str] = {}
    for col in raw_app_cols:
        canon = canonicalize_appliance_name(col)
        if canon in rename_map.values():
            # Keep distinct suffix if two channels map to the same canonical name
            suffix = 2
            while f"{canon}_{suffix}" in rename_map.values():
                suffix += 1
            canon = f"{canon}_{suffix}"
        rename_map[col] = canon
        canonical_app_cols.append(canon)

    if rename_map:
        work = work.rename(columns=rename_map)

    # 5. Numeric coercion and negative value detection
    power_cols = ["aggregate_active_power"] + canonical_app_cols
    missing_values = 0
    invalid_power_rows = 0

    for col in power_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
        missing_values += int(work[col].isna().sum())
        neg_mask = work[col] < 0
        neg_count = int(neg_mask.sum())
        if neg_count > 0:
            invalid_power_rows += neg_count
            warnings.append(f"Column '{col}' had {neg_count} negative readings (physically invalid for active power).")
            work.loc[neg_mask, col] = np.nan
            cleaning_actions.append(f"Replaced {neg_count} negative values in '{col}' with NaN for downstream handling.")

    # 6. Sampling frequency & gaps
    ts_index = pd.DatetimeIndex(work["timestamp"])
    dt_sec = infer_sampling_seconds(ts_index)
    sampling_hz = (1.0 / dt_sec) if (dt_sec and dt_sec > 0) else None
    missing_intervals = 0
    time_coverage = None
    if len(ts_index) >= 2 and dt_sec and dt_sec > 0:
        diffs = np.diff(ts_index.asi8) / 1e9
        missing_intervals = int(np.sum(diffs > (dt_sec * 1.5)))
        if missing_intervals > 0:
            warnings.append(f"Detected {missing_intervals} time gaps exceeding 1.5x median sampling interval ({dt_sec:.2f}s).")
        time_coverage = float((ts_index[-1] - ts_index[0]).total_seconds())

    valid_rows = int(len(work.dropna(subset=["aggregate_active_power"])))
    invalid_rows = max(0, total_rows - valid_rows)

    work = work.reset_index(drop=True)
    report = IngestionQualityReport(
        total_rows=total_rows,
        valid_rows=valid_rows,
        invalid_rows=invalid_rows,
        duplicate_timestamps=dup_count,
        missing_values=missing_values,
        missing_intervals=missing_intervals,
        sampling_frequency_hz=round(sampling_hz, 6) if sampling_hz else None,
        time_coverage_seconds=round(time_coverage, 3) if time_coverage is not None else None,
        appliance_availability=canonical_app_cols,
        warnings=warnings,
        cleaning_actions=cleaning_actions,
    )
    return work, canonical_app_cols, report
