"""Energy analytics endpoints for NEURAWATT."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.inference import EnergyAnalyticsRequest
from app.services.analytics_service import calculate_energy_from_power, get_analytics_summary

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/summary")
def analytics_summary(db: Session = Depends(get_db)) -> dict:
    return get_analytics_summary(db)


@router.post("/energy")
def analytics_energy(req: EnergyAnalyticsRequest) -> dict:
    try:
        return calculate_energy_from_power(
            aggregate_power_watts=req.aggregate_power_watts,
            sampling_seconds=req.sampling_seconds,
            appliance_power_watts=req.appliance_power_watts,
            on_threshold_watts=req.on_threshold_watts,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
