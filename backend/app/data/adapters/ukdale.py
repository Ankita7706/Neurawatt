"""UK-DALE (UK Domestic Appliance-Level Electricity) adapter for NEURAWATT."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import pandas as pd

from app.data.adapters.base import BaseDataAdapter, IngestedDataset
from app.data.adapters.redd import _parse_labels_dat, _read_dat_channel
from app.data.adapters.tabular_utils import canonicalize_appliance_name, standardize_nilm_dataframe

UKDALE_OFFICIAL_URL = "https://jack-kelly.com/data/"


class UKDALEAdapter(BaseDataAdapter):
    """Ingests locally placed UK-DALE household files (house_1, house_2, ...)."""

    source_type = "ukdale"

    def discover_households(self, root_dir: Path) -> List[str]:
        if not root_dir.exists():
            return []
        return sorted(p.name for p in root_dir.iterdir() if p.is_dir() and p.name.startswith("house_"))

    def ingest(
        self,
        path: Path,
        household_id: Optional[str] = None,
        resample_seconds: int = 6,
        **kwargs: Any,
    ) -> IngestedDataset:
        if not path.exists():
            raise FileNotFoundError(
                f"UK-DALE directory not found at '{path}'. "
                f"Please download UK-DALE from {UKDALE_OFFICIAL_URL} "
                "and place house_1/, house_2/, etc. into data/raw/ukdale/."
            )

        households = self.discover_households(path)
        if not households:
            raise FileNotFoundError(
                f"No 'house_*' directories found in '{path}'. "
                f"Expected UK-DALE structure (house_1/labels.dat, channel_1.dat, ...). Official source: {UKDALE_OFFICIAL_URL}"
            )

        target_hh = household_id or households[0]
        hh_dir = path / target_hh
        labels_path = hh_dir / "labels.dat"
        if not hh_dir.exists() or not labels_path.exists():
            raise FileNotFoundError(
                f"UK-DALE household '{target_hh}' missing labels.dat at '{labels_path}'. Available: {households}"
            )

        channel_labels = _parse_labels_dat(labels_path)
        agg_channels = [ch for ch, lbl in channel_labels.items() if lbl.lower() in {"aggregate", "mains"}]
        if not agg_channels:
            agg_channels = [1]

        agg_file = hh_dir / f"channel_{agg_channels[0]}.dat"
        if not agg_file.exists():
            raise FileNotFoundError(f"UK-DALE aggregate file '{agg_file}' not found.")

        merged = _read_dat_channel(agg_file, "aggregate_active_power")
        merged["timestamp"] = pd.to_datetime(merged["timestamp"], unit="s", utc=True)
        merged = merged.set_index("timestamp").resample(f"{resample_seconds}s").mean()

        app_cols: List[str] = []
        for ch, raw_label in channel_labels.items():
            if ch in agg_channels or raw_label.lower() in {"aggregate", "mains"}:
                continue
            ch_file = hh_dir / f"channel_{ch}.dat"
            if not ch_file.exists():
                continue
            canon = canonicalize_appliance_name(raw_label)
            if canon in app_cols:
                canon = f"{canon}_{ch}"
            df_app = _read_dat_channel(ch_file, canon)
            df_app["timestamp"] = pd.to_datetime(df_app["timestamp"], unit="s", utc=True)
            df_app = df_app.set_index("timestamp").resample(f"{resample_seconds}s").mean()
            merged = merged.join(df_app, how="left")
            app_cols.append(canon)

        merged = merged.reset_index()
        clean_df, canonical_apps, report = standardize_nilm_dataframe(
            merged,
            timestamp_col="timestamp",
            aggregate_col="aggregate_active_power",
            appliance_cols=app_cols,
        )
        clean_df["household_id"] = target_hh

        return IngestedDataset(
            dataset_name=f"ukdale_{target_hh}",
            source_type=self.source_type,
            data_origin="real_benchmark",
            household_id=target_hh,
            dataframe=clean_df,
            appliance_columns=canonical_apps,
            quality_report=report,
            source_url=UKDALE_OFFICIAL_URL,
            metadata={"available_households": households, "resample_seconds": resample_seconds},
        )
