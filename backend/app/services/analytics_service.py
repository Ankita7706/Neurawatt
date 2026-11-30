"""Energy analytics service for NEURAWATT."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy.orm import Session

from app.database.models import InferenceRecord


def calculate_energy_from_power(
    aggregate_power_watts: List[float],
    sampling_seconds: float = 6.0,
    appliance_power_watts: Optional[Dict[str, List[float]]] = None,
    on_threshold_watts: float = 15.0,
) -> Dict[str, Any]:
    """Compute kWh energy consumption, appliance shares, and usage durations."""
    if sampling_seconds <= 0:
        raise ValueError("sampling_seconds must be positive.")
    agg = np.asarray(aggregate_power_watts, dtype=np.float64)
    if agg.size == 0:
        raise ValueError("aggregate_power_watts must not be empty.")

    hours_per_sample = sampling_seconds / 3600.0
    total_kwh = float(np.sum(agg) * hours_per_sample / 1000.0)
    total_duration_minutes = float((len(agg) * sampling_seconds) / 60.0)

    appliance_stats: Dict[str, Dict[str, float]] = {}
    highest_app: Optional[str] = None
    highest_kwh = -1.0

    if appliance_power_watts:
        for app, series in appliance_power_watts.items():
            arr = np.asarray(series, dtype=np.float64)
            kwh = float(np.sum(arr) * hours_per_sample / 1000.0)
            share_pct = float((kwh / total_kwh) * 100.0) if total_kwh > 0 else 0.0
            on_samples = int(np.sum(arr >= on_threshold_watts))
            usage_min = float((on_samples * sampling_seconds) / 60.0)
            appliance_stats[app] = {
                "energy_kwh": round(kwh, 5),
                "mean_watts": round(float(np.mean(arr)), 2),
                "peak_watts": round(float(np.max(arr)), 2),
                "percentage_share": round(share_pct, 2),
                "usage_duration_minutes": round(usage_min, 2),
            }
            if kwh > highest_kwh:
                highest_kwh = kwh
                highest_app = app

    return {
        "total_energy_kwh": round(total_kwh, 5),
        "mean_aggregate_watts": round(float(np.mean(agg)), 2),
        "peak_aggregate_watts": round(float(np.max(agg)), 2),
        "monitoring_duration_minutes": round(total_duration_minutes, 2),
        "highest_consuming_appliance": highest_app,
        "appliance_breakdown": appliance_stats,
    }


def get_analytics_summary(db: Session) -> Dict[str, Any]:
    """Summarize energy statistics across stored inference records."""
    records = db.query(InferenceRecord).order_by(InferenceRecord.created_at.desc()).limit(100).all()
    if not records:
        return {
            "inference_count": 0,
            "total_energy_kwh": 0.0,
            "highest_consuming_appliance": None,
            "appliance_breakdown": {},
            "message": "No inference records available yet.",
        }

    total_kwh = sum(r.total_energy_kwh for r in records)
    agg_app_kwh: Dict[str, float] = {}
    for rec in records:
        for app, stats in (rec.appliance_summary_json or {}).items():
            agg_app_kwh[app] = agg_app_kwh.get(app, 0.0) + float(stats.get("energy_kwh", 0.0))

    breakdown: Dict[str, Dict[str, float]] = {}
    highest_app: Optional[str] = None
    highest_val = -1.0
    for app, kwh in agg_app_kwh.items():
        share = (kwh / total_kwh * 100.0) if total_kwh > 0 else 0.0
        breakdown[app] = {
            "estimated_energy_kwh": round(kwh, 5),
            "percentage_share": round(share, 2),
        }
        if kwh > highest_val:
            highest_val = kwh
            highest_app = app

    return {
        "inference_count": len(records),
        "total_energy_kwh": round(total_kwh, 5),
        "highest_consuming_appliance": highest_app,
        "appliance_breakdown": breakdown,
    }
