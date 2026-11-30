"""REDD (Reference Energy Disaggregation Dataset) adapter for NEURAWATT."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.data.adapters.base import BaseDataAdapter, IngestedDataset
from app.data.adapters.tabular_utils import canonicalize_appliance_name, standardize_nilm_dataframe

REDD_OFFICIAL_URL = "http://redd.csail.mit.edu/"


def _read_dat_channel(dat_path: Path, col_name: str) -> pd.DataFrame:
    df = pd.read_csv(
        dat_path,
        sep=r"\s+",
        header=None,
        names=["timestamp", col_name],
        dtype={"timestamp": "float64", col_name: "float64"},
    )
    return df


def _parse_labels_dat(labels_path: Path) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].isdigit():
            mapping[int(parts[0])] = " ".join(parts[1:])
    return mapping


class REDDAdapter(BaseDataAdapter):
    """Ingests locally placed REDD low-frequency household files (house_1, house_2, ...)."""

    source_type = "redd"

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
                f"REDD directory not found at '{path}'. "
                f"Please download REDD from {REDD_OFFICIAL_URL} (license required) "
                "and place house_1/, house_2/, etc. into data/raw/redd/."
            )

        households = self.discover_households(path)
        if not households:
            raise FileNotFoundError(
                f"No 'house_*' directories found in '{path}'. "
                f"Expected REDD structure (house_1/labels.dat, channel_1.dat, ...). Official source: {REDD_OFFICIAL_URL}"
            )

        target_hh = household_id or households[0]
        hh_dir = path / target_hh
        labels_path = hh_dir / "labels.dat"
        if not hh_dir.exists() or not labels_path.exists():
            raise FileNotFoundError(
                f"REDD household '{target_hh}' missing labels.dat at '{labels_path}'. Available: {households}"
            )

        channel_labels = _parse_labels_dat(labels_path)
        mains_channels = [ch for ch, lbl in channel_labels.items() if "mains" in lbl.lower()]
        if not mains_channels:
            mains_channels = [1, 2]

        merged: Optional[pd.DataFrame] = None
        for ch in mains_channels:
            ch_file = hh_dir / f"channel_{ch}.dat"
            if ch_file.exists():
                df_ch = _read_dat_channel(ch_file, f"mains_{ch}")
                df_ch["timestamp"] = pd.to_datetime(df_ch["timestamp"], unit="s", utc=True)
                df_ch = df_ch.set_index("timestamp").resample(f"{resample_seconds}s").mean()
                merged = df_ch if merged is None else merged.join(df_ch, how="outer")

        if merged is None or merged.empty:
            raise FileNotFoundError(f"No valid mains channel_*.dat files found in '{hh_dir}'.")

        merged["aggregate_active_power"] = merged.sum(axis=1, min_count=1)
        merged = merged[["aggregate_active_power"]]

        app_cols: List[str] = []
        for ch, raw_label in channel_labels.items():
            if ch in mains_channels or "mains" in raw_label.lower():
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
            dataset_name=f"redd_{target_hh}",
            source_type=self.source_type,
            data_origin="real_benchmark",
            household_id=target_hh,
            dataframe=clean_df,
            appliance_columns=canonical_apps,
            quality_report=report,
            source_url=REDD_OFFICIAL_URL,
            metadata={"available_households": households, "resample_seconds": resample_seconds},
        )
