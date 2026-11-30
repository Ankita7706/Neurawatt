"""Generic Parquet adapter for NEURAWATT."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import pandas as pd

from app.data.adapters.base import BaseDataAdapter, IngestedDataset
from app.data.adapters.tabular_utils import standardize_nilm_dataframe


class ParquetAdapter(BaseDataAdapter):
    """Ingest generic Parquet time-series files into canonical NILM format."""

    source_type = "parquet"

    def ingest(
        self,
        path: Path,
        household_id: Optional[str] = None,
        timestamp_col: Optional[str] = None,
        aggregate_col: Optional[str] = None,
        appliance_cols: Optional[List[str]] = None,
        data_origin: str = "user_measured",
        **kwargs: Any,
    ) -> IngestedDataset:
        if not path.exists():
            raise FileNotFoundError(f"Parquet file not found: {path}")

        raw_df = pd.read_parquet(path)
        clean_df, app_cols, report = standardize_nilm_dataframe(
            raw_df,
            timestamp_col=timestamp_col,
            aggregate_col=aggregate_col,
            appliance_cols=appliance_cols,
        )
        hh_id = household_id or path.stem
        if "household_id" not in clean_df.columns:
            clean_df["household_id"] = hh_id

        return IngestedDataset(
            dataset_name=path.stem,
            source_type=self.source_type,
            data_origin=data_origin,
            household_id=hh_id,
            dataframe=clean_df,
            appliance_columns=app_cols,
            quality_report=report,
            metadata={"source_file": path.name},
        )
