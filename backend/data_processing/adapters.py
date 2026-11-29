"""Dataset adapters for Standard CSV, REDD, and UK-DALE energy datasets."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pandas as pd

from backend.config import APPLIANCE_KEYS

REDD_APPLIANCE_ALIASES: Dict[str, str] = {
    "fridge": "refrigerator",
    "refrigerator": "refrigerator",
    "air_conditioner": "air_conditioner",
    "ac": "air_conditioner",
    "washer_dryer": "washing_machine",
    "washing_machine": "washing_machine",
    "tv": "television",
    "television": "television",
    "lighting": "lighting",
    "lights": "lighting",
    "microwave": "microwave",
    "water_heater": "water_heater",
    "electric_heat": "water_heater",
    "other": "other_loads",
    "other_loads": "other_loads",
}

UKDALE_APPLIANCE_ALIASES: Dict[str, str] = {
    **REDD_APPLIANCE_ALIASES,
    "fridge_freezer": "refrigerator",
    "boiler": "water_heater",
    "immersion_heater": "water_heater",
    "kettle": "microwave",
    "television_living_room": "television",
}


def detect_dataset_format(columns: List[str]) -> str:
    """Heuristically detect whether a CSV matches REDD, UK-DALE, or Standard format."""
    lower = {c.lower().strip() for c in columns}
    if "unix_timestamp" in lower or "main1" in lower or "washer_dryer" in lower or "mains" in lower:
        return "redd"
    if "aggregate" in lower or "channel_1" in lower or "fridge_freezer" in lower:
        return "uk_dale"
    return "standard"


def _parse_timestamp_series(series: pd.Series) -> pd.Series:
    """Parse ISO datetime strings or Unix epoch seconds/milliseconds."""
    if pd.api.types.is_numeric_dtype(series):
        median_val = float(series.dropna().median()) if len(series.dropna()) > 0 else 0.0
        unit = "ms" if median_val > 1e12 else "s"
        return pd.to_datetime(series, unit=unit, errors="coerce")
    return pd.to_datetime(series, errors="coerce")


def adapt_dataset(
    raw_df: pd.DataFrame,
    adapter: str = "auto",
    column_mapping: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Normalize an uploaded or loaded DataFrame into NEURAWATT's canonical schema.

    Returns:
        (normalized_df, metadata_dict)
    """
    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    detected = detect_dataset_format(list(df.columns)) if adapter == "auto" else adapter
    mapping = {k: v for k, v in (column_mapping or {}).items() if v}

    out = pd.DataFrame()
    col_lookup = {c.lower(): c for c in df.columns}

    # 1. Timestamp
    ts_col = mapping.get("timestamp")
    if not ts_col:
        for candidate in ("timestamp", "time", "datetime", "date", "unix_timestamp", "ts"):
            if candidate in col_lookup:
                ts_col = col_lookup[candidate]
                break
    if ts_col and ts_col in df.columns:
        out["timestamp"] = _parse_timestamp_series(df[ts_col])
    else:
        raise ValueError("Could not locate a timestamp column. Please map the Timestamp field.")

    # 2. Aggregate active power
    agg_col = mapping.get("aggregate_power_w")
    if not agg_col:
        if detected == "redd" and "main1" in col_lookup and "main2" in col_lookup:
            out["aggregate_power_w"] = pd.to_numeric(df[col_lookup["main1"]], errors="coerce") + pd.to_numeric(
                df[col_lookup["main2"]], errors="coerce"
            )
            agg_col = "main1 + main2"
        else:
            for candidate in (
                "aggregate_power_w",
                "aggregate",
                "mains",
                "active_power",
                "power",
                "total_power",
                "channel_1",
                "p_agg",
            ):
                if candidate in col_lookup:
                    agg_col = col_lookup[candidate]
                    break
    if "aggregate_power_w" not in out.columns:
        if agg_col and agg_col in df.columns:
            out["aggregate_power_w"] = pd.to_numeric(df[agg_col], errors="coerce")
        else:
            raise ValueError("Could not locate an aggregate active power column. Please map Aggregate Power.")

    # 3. Optional electrical fields
    optional_candidates = {
        "reactive_power_var": ("reactive_power_var", "reactive_power", "q_var", "reactive"),
        "voltage_v": ("voltage_v", "voltage", "v_rms", "v"),
        "current_a": ("current_a", "current", "i_rms", "i"),
    }
    for target_col, candidates in optional_candidates.items():
        mapped = mapping.get(target_col)
        if mapped and mapped in df.columns:
            out[target_col] = pd.to_numeric(df[mapped], errors="coerce")
        else:
            for cand in candidates:
                if cand in col_lookup:
                    out[target_col] = pd.to_numeric(df[col_lookup[cand]], errors="coerce")
                    break

    # 4. Optional ground-truth appliance columns
    alias_map = UKDALE_APPLIANCE_ALIASES if detected == "uk_dale" else REDD_APPLIANCE_ALIASES
    gt_columns: List[str] = []
    for col in df.columns:
        low = col.lower()
        canonical = mapping.get(col) or alias_map.get(low)
        if canonical in APPLIANCE_KEYS:
            out[f"gt_{canonical}"] = pd.to_numeric(df[col], errors="coerce")
            gt_columns.append(canonical)

    meta = {
        "adapter_used": detected,
        "timestamp_source": ts_col or "unknown",
        "aggregate_source": agg_col or "unknown",
        "ground_truth_appliances": ",".join(sorted(set(gt_columns))) if gt_columns else "none",
    }
    return out, meta
