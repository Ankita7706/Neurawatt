"""Common internal data structures and base adapter interface for NILM ingestion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class IngestionQualityReport:
    """Structured quality report produced on every raw dataset ingestion."""

    total_rows: int
    valid_rows: int
    invalid_rows: int
    duplicate_timestamps: int
    missing_values: int
    missing_intervals: int
    sampling_frequency_hz: Optional[float]
    time_coverage_seconds: Optional[float]
    appliance_availability: List[str]
    warnings: List[str] = field(default_factory=list)
    cleaning_actions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "invalid_rows": self.invalid_rows,
            "duplicate_timestamps": self.duplicate_timestamps,
            "missing_values": self.missing_values,
            "missing_intervals": self.missing_intervals,
            "sampling_frequency_hz": self.sampling_frequency_hz,
            "time_coverage_seconds": self.time_coverage_seconds,
            "appliance_availability": self.appliance_availability,
            "warnings": self.warnings,
            "cleaning_actions": self.cleaning_actions,
        }


@dataclass
class IngestedDataset:
    """Normalized internal representation of an ingested NILM dataset."""

    dataset_name: str
    source_type: str
    data_origin: str  # "real_benchmark", "user_measured", "synthetic"
    household_id: str
    dataframe: pd.DataFrame
    appliance_columns: List[str]
    quality_report: IngestionQualityReport
    source_url: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseDataAdapter(ABC):
    """Abstract base class for NILM dataset adapters."""

    source_type: str = "generic"

    @abstractmethod
    def ingest(self, path: Path, household_id: Optional[str] = None, **kwargs: Any) -> IngestedDataset:
        """Load data from local path into canonical internal DataFrame format."""
