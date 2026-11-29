"""Energy consumption, cost estimation, and historical aggregation analytics."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.config import APPLIANCE_CATALOG, APPLIANCE_KEYS


def estimate_interval_hours(df: pd.DataFrame) -> float:
    """Estimate median sampling interval in hours."""
    if len(df) < 2:
        return 5.0 / 60.0
    diffs = pd.to_datetime(df["timestamp"]).diff().dropna().dt.total_seconds()
    median_sec = float(diffs.median()) if len(diffs) > 0 else 300.0
    return max(median_sec, 1.0) / 3600.0


def compute_overview_kpis(
    df: pd.DataFrame,
    tariff_inr_per_kwh: float,
    lang: str = "en",
) -> Dict[str, Any]:
    """Compute Overview KPIs and Energy Summary from disaggregated DataFrame."""
    if df.empty:
        return {
            "current_power_w": 0.0,
            "today_energy_kwh": 0.0,
            "today_cost_inr": 0.0,
            "est_monthly_kwh": 0.0,
            "est_monthly_bill_inr": 0.0,
            "active_appliances_count": 0,
            "prev_day_energy_kwh": 0.0,
            "prev_day_delta_pct": 0.0,
            "peak_period": "N/A",
            "peak_power_w": 0.0,
            "dt_hours": 5.0 / 60.0,
        }

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp")
    dt_hours = estimate_interval_hours(work)

    latest = work.iloc[-1]
    current_power_w = float(latest["aggregate_power_w"])

    active_count = 0
    for key in APPLIANCE_KEYS:
        if key in work.columns:
            thresh = float(APPLIANCE_CATALOG[key]["active_threshold_w"])
            if float(latest[key]) >= thresh:
                active_count += 1

    end_ts = work["timestamp"].iloc[-1]
    day_start = end_ts - pd.Timedelta(hours=24)
    prev_day_start = day_start - pd.Timedelta(hours=24)

    today_df = work[work["timestamp"] > day_start]
    prev_df = work[(work["timestamp"] > prev_day_start) & (work["timestamp"] <= day_start)]

    today_energy_kwh = float(today_df["aggregate_power_w"].sum() * dt_hours / 1000.0)
    prev_day_energy_kwh = float(prev_df["aggregate_power_w"].sum() * dt_hours / 1000.0) if not prev_df.empty else today_energy_kwh

    if prev_day_energy_kwh > 0:
        prev_day_delta_pct = ((today_energy_kwh - prev_day_energy_kwh) / prev_day_energy_kwh) * 100.0
    else:
        prev_day_delta_pct = 0.0

    # Peak hour in last 24h
    peak_source = today_df if not today_df.empty else work
    hourly = peak_source.set_index("timestamp")["aggregate_power_w"].resample("1h").mean().dropna()
    if not hourly.empty:
        peak_ts = hourly.idxmax()
        peak_power_w = float(hourly.max())
        peak_period = f"{peak_ts.strftime('%I:%M %p')} - {(peak_ts + pd.Timedelta(hours=1)).strftime('%I:%M %p')}"
    else:
        peak_period = "N/A"
        peak_power_w = current_power_w

    # Monthly projection based on average daily kWh across dataset
    total_days = max((work["timestamp"].iloc[-1] - work["timestamp"].iloc[0]).total_seconds() / 86400.0, 1.0)
    total_kwh = float(work["aggregate_power_w"].sum() * dt_hours / 1000.0)
    avg_daily_kwh = total_kwh / total_days
    est_monthly_kwh = avg_daily_kwh * 30.0
    est_monthly_bill_inr = est_monthly_kwh * tariff_inr_per_kwh
    today_cost_inr = today_energy_kwh * tariff_inr_per_kwh

    return {
        "current_power_w": round(current_power_w, 1),
        "today_energy_kwh": round(today_energy_kwh, 2),
        "today_cost_inr": round(today_cost_inr, 2),
        "est_monthly_kwh": round(est_monthly_kwh, 1),
        "est_monthly_bill_inr": round(est_monthly_bill_inr, 2),
        "active_appliances_count": active_count,
        "prev_day_energy_kwh": round(prev_day_energy_kwh, 2),
        "prev_day_delta_pct": round(prev_day_delta_pct, 1),
        "peak_period": peak_period,
        "peak_power_w": round(peak_power_w, 1),
        "dt_hours": dt_hours,
    }


def compute_appliance_breakdown(
    df: pd.DataFrame,
    tariff_inr_per_kwh: float,
    lang: str = "en",
) -> List[Dict[str, Any]]:
    """Compute per-appliance current power, daily/weekly/monthly kWh, cost, and share."""
    if df.empty:
        return []

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp")
    dt_hours = estimate_interval_hours(work)

    end_ts = work["timestamp"].iloc[-1]
    day_df = work[work["timestamp"] > end_ts - pd.Timedelta(hours=24)]
    week_df = work[work["timestamp"] > end_ts - pd.Timedelta(days=7)]
    latest = work.iloc[-1]

    total_days = max((end_ts - work["timestamp"].iloc[0]).total_seconds() / 86400.0, 1.0)
    total_appliance_kwh = 0.0
    raw_rows: List[Dict[str, Any]] = []

    for key in APPLIANCE_KEYS:
        meta = APPLIANCE_CATALOG[key]
        col = work[key] if key in work.columns else pd.Series(0.0, index=work.index)
        cur_w = float(latest[key]) if key in work.columns else 0.0
        daily_kwh = float(day_df[key].sum() * dt_hours / 1000.0) if key in day_df.columns else 0.0
        weekly_kwh = float(week_df[key].sum() * dt_hours / 1000.0) if key in week_df.columns else 0.0
        dataset_kwh = float(col.sum() * dt_hours / 1000.0)
        monthly_kwh = (dataset_kwh / total_days) * 30.0
        total_appliance_kwh += daily_kwh

        raw_rows.append(
            {
                "key": key,
                "name": meta["name_or"] if lang == "or" else meta["name"],
                "name_en": meta["name"],
                "icon": meta["icon"],
                "color": meta["color"],
                "category": meta["category"],
                "current_power_w": round(cur_w, 1),
                "is_active": cur_w >= float(meta["active_threshold_w"]),
                "daily_kwh": round(daily_kwh, 3),
                "weekly_kwh": round(weekly_kwh, 2),
                "monthly_kwh": round(monthly_kwh, 2),
                "daily_cost_inr": round(daily_kwh * tariff_inr_per_kwh, 2),
                "monthly_cost_inr": round(monthly_kwh * tariff_inr_per_kwh, 2),
            }
        )

    denom = max(total_appliance_kwh, 1e-6)
    for row in raw_rows:
        row["share_pct"] = round((row["daily_kwh"] / denom) * 100.0, 1)

    return raw_rows


def compute_historical_aggregations(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Compute daily, weekly, and monthly energy aggregations (kWh)."""
    if df.empty:
        empty = pd.DataFrame()
        return {"daily": empty, "weekly": empty, "monthly": empty}

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work = work.sort_values("timestamp").set_index("timestamp")
    dt_hours = estimate_interval_hours(df)

    power_cols = ["aggregate_power_w"] + [k for k in APPLIANCE_KEYS if k in work.columns]
    kwh_df = work[power_cols] * dt_hours / 1000.0
    kwh_df["disaggregated_sum_kwh"] = kwh_df[[k for k in APPLIANCE_KEYS if k in kwh_df.columns]].sum(axis=1)
    kwh_df = kwh_df.rename(columns={"aggregate_power_w": "aggregate_kwh"})

    daily = kwh_df.resample("1D").sum().reset_index()
    weekly = kwh_df.resample("1W").sum().reset_index()
    monthly = kwh_df.resample("1ME").sum().reset_index()

    return {"daily": daily, "weekly": weekly, "monthly": monthly}
