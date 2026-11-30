"""Disaggregation inference endpoints for NEURAWATT."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.inference import DisaggregateRequest
from app.services.inference_service import run_disaggregation_inference

router = APIRouter(prefix="/inference", tags=["inference"])


@router.post("/disaggregate")
def disaggregate_power(req: DisaggregateRequest, db: Session = Depends(get_db)) -> dict:
    """Estimate individual appliance power traces in Watts from aggregate power readings."""
    return run_disaggregation_inference(
        db=db,
        aggregate_power_watts=req.aggregate_power_watts,
        sampling_rate_hz=req.sampling_rate_hz,
        model_id=req.model_id,
        appliances=req.appliances,
    )
