"""API v1 router aggregating all NEURAWATT endpoint modules."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.endpoints import analytics, datasets, health, inference, simulation, training

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health.router)
api_v1_router.include_router(datasets.router)
api_v1_router.include_router(training.router)
api_v1_router.include_router(inference.router)
api_v1_router.include_router(simulation.router)
api_v1_router.include_router(analytics.router)
