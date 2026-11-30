"""Pydantic schemas for household real-time simulation."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class SimulationStartRequest(BaseModel):
    household_profile: str = Field(default="medium", pattern="^(small|medium|high_consumption)$")
    duration_seconds: int = Field(default=3600, ge=60, le=86400)
    sampling_seconds: int = Field(default=6, ge=1, le=60)
    speed: float = Field(default=5.0, ge=0.1, le=100.0)
    seed: int = Field(default=42, ge=0)
    appliances: Optional[List[str]] = None
    model_id: Optional[str] = Field(default=None, max_length=64)
