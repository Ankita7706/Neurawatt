"""Pydantic schemas for model training and evaluation."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class TrainModelRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1, max_length=64)
    architecture: str = Field(default="cnn1d", pattern="^(cnn1d|autoencoder_cnn1d)$")
    model_name: Optional[str] = Field(default=None, max_length=128)
    epochs: int = Field(default=15, ge=1, le=500)
    batch_size: int = Field(default=32, ge=1, le=512)
    learning_rate: float = Field(default=0.001, gt=0.0, le=0.5)
    selected_appliances: Optional[List[str]] = None
    seed: int = Field(default=42, ge=0)
    run_in_background: bool = False
