"""Household real-time simulation endpoints for NEURAWATT."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.simulation import SimulationStartRequest
from app.services.simulation_service import get_simulator

router = APIRouter(prefix="/simulation", tags=["simulation"])


@router.post("/start")
def start_simulation(req: SimulationStartRequest, db: Session = Depends(get_db)) -> dict:
    return get_simulator().start(
        db=db,
        household_profile=req.household_profile,
        duration_seconds=req.duration_seconds,
        sampling_seconds=req.sampling_seconds,
        speed=req.speed,
        seed=req.seed,
        appliances=req.appliances,
        model_id=req.model_id,
    )


@router.post("/stop")
def stop_simulation(db: Session = Depends(get_db)) -> dict:
    return get_simulator().stop(db=db)


@router.post("/pause")
def pause_simulation() -> dict:
    return get_simulator().pause()


@router.post("/resume")
def resume_simulation() -> dict:
    return get_simulator().resume()


@router.get("/status")
def simulation_status() -> dict:
    return get_simulator().status()


@router.get("/latest")
def simulation_latest() -> dict:
    latest = get_simulator().latest()
    if latest is None:
        return {"is_simulation": True, "status": "no_data", "latest": None}
    return {"is_simulation": True, "status": "ok", "latest": latest}


@router.get("/history")
def simulation_history(limit: int = Query(default=100, ge=1, le=2000)) -> dict:
    return {"is_simulation": True, "history": get_simulator().history(limit=limit)}
