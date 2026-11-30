"""Pydantic schemas for disaggregation inference and energy analytics."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class DisaggregateRequest(BaseModel):
    aggregate_power_watts: List[float] = Field(..., min_length=1, max_length=50000)
    sampling_rate_hz: Optional[float] = Field(default=None, gt=0.0, le=100.0)
    model_id: Optional[str] = Field(default=None, max_length=64)
    appliances: Optional[List[str]] = None

    @field_validator("aggregate_power_watts")
    @classmethod
    def check_valid_power(cls, v: List[float]) -> List[float]:
        for val in v:
            if val < 0 or val != val:  # NaN or negative check
                raise ValueError("aggregate_power_watts must contain finite non-negative numbers.")
        return v


class EnergyAnalyticsRequest(BaseModel):
    aggregate_power_watts: List[float] = Field(..., min_length=1, max_length=100000)
    sampling_seconds: float = Field(default=6.0, gt=0.0, le=3600.0)
    appliance_power_watts: Optional[Dict[str, List[float]]] = None
    on_threshold_watts: float = Field(default=15.0, ge=0.0)

    @field_validator("aggregate_power_watts")
    @classmethod
    def check_agg_non_negative(cls, v: List[float]) -> List[float]:
        if any(val < 0 or val != val for val in v):
            raise ValueError("aggregate_power_watts must contain finite non-negative numbers.")
        return v
