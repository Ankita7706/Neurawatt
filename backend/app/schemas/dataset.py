"""Pydantic schemas for dataset ingestion, synthetic generation, and processing."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DatasetIngestRequest(BaseModel):
    source_type: str = Field(..., pattern="^(redd|ukdale|csv|parquet)$")
    relative_path: str = Field(..., min_length=1, max_length=256)
    household_id: Optional[str] = Field(default=None, max_length=64)
    resample_seconds: int = Field(default=6, ge=1, le=3600)


class SyntheticGenerateRequest(BaseModel):
    name: str = Field(default="synthetic_nilm", min_length=1, max_length=128)
    household_profile: str = Field(default="medium", pattern="^(small|medium|high_consumption)$")
    scenario_type: str = Field(default="randomized_plausible")
    household_count: int = Field(default=3, ge=1, le=20)
    duration_seconds: int = Field(default=14400, ge=600, le=604800)
    sampling_seconds: int = Field(default=6, ge=1, le=300)
    noise_level: str = Field(default="low", pattern="^(clean|low|moderate|high)$")
    appliances: Optional[List[str]] = None
    seed: int = Field(default=42, ge=0)
    run_in_background: bool = False


class DatasetProcessRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1, max_length=64)
    sampling_seconds: int = Field(default=6, ge=1, le=300)
    window_length: int = Field(default=99, ge=9, le=1024)
    stride: int = Field(default=10, ge=1, le=512)
    normalization_method: str = Field(default="minmax", pattern="^(minmax|zscore)$")
    mode: str = Field(default="seq2seq", pattern="^(seq2seq|seq2point)$")
    augment_train: bool = False
    seed: int = Field(default=42, ge=0)
    run_in_background: bool = False


class DatasetValidateRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1, max_length=64)


class DatasetResponse(BaseModel):
    id: str
    name: str
    version: str
    source_type: str
    data_origin: str
    sampling_frequency_hz: float
    measurement_units: str
    processing_status: str
    quality_status: str
    appliance_availability: List[str]
    household_identifiers: List[str]
    metadata_json: Dict[str, Any] = Field(default_factory=dict)
