"""Tests for dataset ingestion, REDD/UK-DALE adapters, alignment, resampling, and cleaning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.data.adapters.csv_adapter import CSVAdapter
from app.data.adapters.parquet_adapter import ParquetAdapter
from app.data.adapters.redd import REDDAdapter
from app.data.adapters.ukdale import UKDALEAdapter
from app.data.preprocessing.alignment import align_streams
from app.data.preprocessing.cleaning import clean_nilm_dataframe
from app.data.preprocessing.resampling import resample_nilm_dataframe


def test_csv_and_parquet_ingestion_with_quality_report(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",  # duplicate
                "2026-01-01T00:00:06Z",
                "2026-01-01T00:00:12Z",
                "2026-01-01T00:00:30Z",  # gap
            ],
            "aggregate_active_power": [200.0, 200.0, -5.0, 1500.0, 220.0],  # negative reading
            "fridge": [120.0, 120.0, 120.0, 120.0, 120.0],
            "kettle": [0.0, 0.0, 0.0, 1380.0, 0.0],
        }
    )
    csv_path = tmp_path / "sample.csv"
    pq_path = tmp_path / "sample.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(pq_path, index=False)

    res_csv = CSVAdapter().ingest(csv_path, household_id="hh_test")
    assert res_csv.quality_report.duplicate_timestamps == 1
    assert res_csv.quality_report.missing_intervals == 1
    assert "refrigerator" in res_csv.appliance_columns
    assert "electric_kettle" in res_csv.appliance_columns

    res_pq = ParquetAdapter().ingest(pq_path, household_id="hh_test")
    assert len(res_pq.dataframe) == 4


def test_redd_and_ukdale_missing_errors_and_fixture_ingestion(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        REDDAdapter().ingest(tmp_path / "nonexistent_redd")
    with pytest.raises(FileNotFoundError):
        UKDALEAdapter().ingest(tmp_path / "nonexistent_ukdale")

    # Create minimal REDD-format fixture
    redd_dir = tmp_path / "redd" / "house_1"
    redd_dir.mkdir(parents=True)
    (redd_dir / "labels.dat").write_text("1 mains\n2 mains\n3 refrigerator\n", encoding="utf-8")
    ts = [1700000000 + i * 6 for i in range(10)]
    (redd_dir / "channel_1.dat").write_text("\n".join(f"{t} 100.0" for t in ts), encoding="utf-8")
    (redd_dir / "channel_2.dat").write_text("\n".join(f"{t} 50.0" for t in ts), encoding="utf-8")
    (redd_dir / "channel_3.dat").write_text("\n".join(f"{t} 120.0" for t in ts), encoding="utf-8")

    ingested = REDDAdapter().ingest(tmp_path / "redd", household_id="house_1", resample_seconds=6)
    assert ingested.data_origin == "real_benchmark"
    assert "refrigerator" in ingested.appliance_columns
    assert np.allclose(ingested.dataframe["aggregate_active_power"].to_numpy(), 150.0)


def test_cleaning_alignment_and_resampling() -> None:
    ts_agg = pd.date_range("2026-01-01T00:00:00Z", periods=20, freq="3s")
    agg_df = pd.DataFrame({"timestamp": ts_agg, "aggregate_active_power": np.full(20, 300.0)})
    app_df = pd.DataFrame({"timestamp": ts_agg[::2], "refrigerator": np.full(10, 130.0)})

    aligned = align_streams(agg_df, {"refrigerator": app_df}, tolerance_seconds=3)
    assert len(aligned) == 20
    assert "refrigerator" in aligned.columns

    aligned.loc[2, "aggregate_active_power"] = np.nan
    cleaned = clean_nilm_dataframe(aligned, ["aggregate_active_power", "refrigerator"])
    assert cleaned.dataframe["aggregate_active_power"].isna().sum() == 0

    resampled = resample_nilm_dataframe(cleaned.dataframe, sampling_seconds=6, power_columns=["aggregate_active_power", "refrigerator"])
    assert len(resampled) == 10
