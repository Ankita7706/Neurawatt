"""Dataset orchestration service for ingestion, synthetic generation, validation, and ML prep."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.data.adapters.csv_adapter import CSVAdapter
from app.data.adapters.parquet_adapter import ParquetAdapter
from app.data.adapters.redd import REDDAdapter
from app.data.adapters.ukdale import UKDALEAdapter
from app.data.datasets.exporter import (
    compute_sha256,
    export_timeseries_dataset,
    export_window_split,
    write_dataset_manifest,
)
from app.data.preprocessing.augmentation import augment_training_windows
from app.data.preprocessing.cleaning import clean_nilm_dataframe
from app.data.preprocessing.normalization import NILMNormalizer
from app.data.preprocessing.resampling import resample_nilm_dataframe
from app.data.preprocessing.windowing import create_windows_from_dataframe, split_dataframe_leakage_safe
from app.data.synthetic.household_generator import generate_household_timeline
from app.data.synthetic.scenario_generator import generate_scenario
from app.data.synthetic.validation import validate_synthetic_dataset
from app.database.models import Dataset, DatasetQualityReport, DatasetVersion, Household, SyntheticScenario
from app.utils.validation import safe_resolve_path


def ingest_local_dataset(
    db: Session,
    source_type: str,
    relative_path: str,
    household_id: Optional[str] = None,
    resample_seconds: int = 6,
) -> Dataset:
    """Ingest a local REDD, UK-DALE, CSV, or Parquet dataset and persist metadata."""
    settings = get_settings()
    st = source_type.lower().strip()

    # Restrict path resolution inside configured raw_data_path
    resolved_path = safe_resolve_path(settings.raw_data_path, relative_path)

    if st == "redd":
        ingested = REDDAdapter().ingest(resolved_path, household_id=household_id, resample_seconds=resample_seconds)
    elif st == "ukdale":
        ingested = UKDALEAdapter().ingest(resolved_path, household_id=household_id, resample_seconds=resample_seconds)
    elif st == "csv":
        ingested = CSVAdapter().ingest(resolved_path, household_id=household_id)
    elif st == "parquet":
        ingested = ParquetAdapter().ingest(resolved_path, household_id=household_id)
    else:
        raise ValueError(f"Unsupported source_type '{source_type}'.")

    dataset_id = f"ds_{st}_{uuid.uuid4().hex[:8]}"
    out_dir = settings.processed_data_path / st / dataset_id
    exported = export_timeseries_dataset(ingested.dataframe, out_dir, basename="ingested")

    report_id = f"qr_{uuid.uuid4().hex[:8]}"
    report_path = settings.reports_path / f"{report_id}.json"
    report_path.write_text(json.dumps(ingested.quality_report.to_dict(), indent=2), encoding="utf-8")

    ds_row = Dataset(
        id=dataset_id,
        name=ingested.dataset_name,
        version="1.0.0",
        source_type=st,
        data_origin=ingested.data_origin,
        source_url=ingested.source_url,
        sampling_frequency_hz=ingested.quality_report.sampling_frequency_hz or (1.0 / resample_seconds),
        measurement_units="watts",
        download_status="local",
        processing_status="ingested",
        quality_status="valid" if ingested.quality_report.valid_rows > 0 else "invalid",
        file_location=exported["parquet"],
        appliance_availability=ingested.appliance_columns,
        household_identifiers=[ingested.household_id],
        metadata_json={"csv_path": exported["csv"], "parquet_path": exported["parquet"], **ingested.metadata},
    )
    db.add(ds_row)

    qr_row = DatasetQualityReport(
        id=report_id,
        dataset_id=dataset_id,
        total_rows=ingested.quality_report.total_rows,
        valid_rows=ingested.quality_report.valid_rows,
        invalid_rows=ingested.quality_report.invalid_rows,
        duplicate_timestamps=ingested.quality_report.duplicate_timestamps,
        missing_values=ingested.quality_report.missing_values,
        missing_intervals=ingested.quality_report.missing_intervals,
        sampling_frequency_hz=ingested.quality_report.sampling_frequency_hz,
        time_coverage_seconds=ingested.quality_report.time_coverage_seconds,
        warnings_json=ingested.quality_report.warnings,
        cleaning_actions_json=ingested.quality_report.cleaning_actions,
        report_file_path=str(report_path),
    )
    db.add(qr_row)
    db.commit()
    db.refresh(ds_row)
    return ds_row


def generate_and_register_synthetic_dataset(
    db: Session,
    name: str = "synthetic_nilm",
    household_profile: str = "medium",
    scenario_type: str = "randomized_plausible",
    household_count: int = 3,
    duration_seconds: int = 14400,
    sampling_seconds: int = 6,
    noise_level: str = "low",
    appliances: Optional[List[str]] = None,
    seed: int = 42,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Dict[str, Any]:
    """Generate one or more synthetic households, validate them, export, and register in DB."""
    settings = get_settings()
    dataset_id = f"ds_synth_{uuid.uuid4().hex[:8]}"
    frames: List[pd.DataFrame] = []
    validation_summaries: List[Dict[str, Any]] = []
    common_apps: Optional[List[str]] = None

    for idx in range(household_count):
        hh_id = f"synth_hh_{idx + 1}"
        hh_seed = seed + idx * 101
        if scenario_type == "household_profile":
            gen = generate_household_timeline(
                household_id=hh_id,
                profile_name=household_profile,
                duration_seconds=duration_seconds,
                sampling_seconds=sampling_seconds,
                appliances=appliances,
                noise_level=noise_level,
                seed=hh_seed,
            )
        else:
            gen = generate_scenario(
                scenario_type=scenario_type,
                household_id=hh_id,
                household_profile=household_profile,
                sampling_seconds=sampling_seconds,
                noise_level=noise_level,
                seed=hh_seed,
                duration_seconds=duration_seconds,
                appliances=appliances,
            )

        val_res = validate_synthetic_dataset(gen)
        validation_summaries.append({"household_id": hh_id, **val_res.to_dict()})
        if not val_res.passed:
            raise ValueError(f"Synthetic validation failed for {hh_id}: {val_res.errors}")

        frames.append(gen.dataframe)
        if common_apps is None:
            common_apps = gen.appliance_columns

        db.add(
            Household(
                id=f"{dataset_id}_{hh_id}",
                dataset_id=dataset_id,
                name=hh_id,
                profile_type=household_profile,
                data_origin="synthetic",
                appliances_json=gen.appliance_columns,
                metadata_json={"seed": hh_seed, "noise_level": noise_level},
            )
        )
        if progress_callback:
            progress_callback(10.0 + ((idx + 1) / max(1, household_count)) * 60.0)

    combined_df = pd.concat(frames, ignore_index=True)
    out_dir = settings.synthetic_data_path / "households" / dataset_id
    exported = export_timeseries_dataset(combined_df, out_dir, basename="synthetic_timeseries")

    scenario_id = f"scen_{uuid.uuid4().hex[:8]}"
    db.add(
        SyntheticScenario(
            id=scenario_id,
            dataset_id=dataset_id,
            scenario_type=scenario_type,
            household_profile=household_profile,
            noise_level=noise_level,
            seed=seed,
            duration_seconds=duration_seconds,
            sampling_seconds=sampling_seconds,
            file_path=exported["parquet"],
            validation_passed=True,
        )
    )

    ds_row = Dataset(
        id=dataset_id,
        name=name,
        version="1.0.0",
        source_type="synthetic",
        data_origin="synthetic",
        source_url=None,
        sampling_frequency_hz=1.0 / sampling_seconds,
        measurement_units="watts",
        download_status="generated",
        processing_status="raw_synthetic",
        quality_status="validated",
        file_location=exported["parquet"],
        appliance_availability=common_apps or [],
        household_identifiers=[f"synth_hh_{i + 1}" for i in range(household_count)],
        metadata_json={
            "scenario_type": scenario_type,
            "household_profile": household_profile,
            "noise_level": noise_level,
            "seed": seed,
            "sample_count": int(len(combined_df)),
            "csv_path": exported["csv"],
            "parquet_path": exported["parquet"],
            "validation": validation_summaries,
        },
    )
    db.add(ds_row)
    db.commit()
    db.refresh(ds_row)

    if progress_callback:
        progress_callback(100.0)

    return {
        "dataset_id": dataset_id,
        "output_path": exported["parquet"],
        "sample_count": int(len(combined_df)),
        "appliances": common_apps or [],
        "validation_passed": True,
    }


def process_and_window_dataset(
    db: Session,
    dataset_id: str,
    sampling_seconds: int = 6,
    window_length: int = 99,
    stride: int = 10,
    normalization_method: str = "minmax",
    mode: str = "seq2seq",
    augment_train: bool = False,
    seed: int = 42,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Dict[str, Any]:
    """Clean, resample, split without leakage, window, normalize, and export model-ready data."""
    settings = get_settings()
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if ds is None:
        raise ValueError(f"Dataset '{dataset_id}' not found.")

    src_path = Path(ds.file_location)
    if not src_path.exists():
        raise FileNotFoundError(f"Dataset file missing at '{src_path}'.")

    df = pd.read_parquet(src_path) if src_path.suffix == ".parquet" else pd.read_csv(src_path)
    app_cols: List[str] = list(ds.appliance_availability or [])
    power_cols = ["aggregate_active_power"] + app_cols

    # Clean & resample per household to avoid mixing household timelines
    cleaned_frames: List[pd.DataFrame] = []
    transformations: List[str] = []
    if "household_id" in df.columns:
        for _, grp in df.groupby("household_id", sort=False):
            c_res = clean_nilm_dataframe(grp, power_columns=power_cols)
            r_df = resample_nilm_dataframe(c_res.dataframe, sampling_seconds=sampling_seconds, power_columns=power_cols)
            cleaned_frames.append(r_df)
            transformations = c_res.transformations
    else:
        c_res = clean_nilm_dataframe(df, power_columns=power_cols)
        r_df = resample_nilm_dataframe(c_res.dataframe, sampling_seconds=sampling_seconds, power_columns=power_cols)
        cleaned_frames.append(r_df)
        transformations = c_res.transformations

    processed_df = pd.concat(cleaned_frames, ignore_index=True)
    if progress_callback:
        progress_callback(30.0)

    # Leakage-safe split
    splits = split_dataframe_leakage_safe(
        processed_df,
        train_ratio=settings.train_split,
        val_ratio=settings.val_split,
        test_ratio=settings.test_split,
        gap_samples=window_length,
    )

    noise_prof = str((ds.metadata_json or {}).get("noise_level", "unknown"))
    raw_windows: Dict[str, tuple[np.ndarray, np.ndarray, list]] = {}
    for sp_name, sp_df in splits.items():
        if "household_id" in sp_df.columns and sp_df["household_id"].nunique() > 1:
            xs, ys, metas = [], [], []
            for _, h_df in sp_df.groupby("household_id", sort=False):
                x_h, y_h, m_h = create_windows_from_dataframe(
                    h_df,
                    appliance_columns=app_cols,
                    window_length=window_length,
                    stride=stride,
                    mode=mode,
                    source_dataset=ds.name,
                    data_origin=ds.data_origin,
                    sampling_seconds=sampling_seconds,
                    split_name=sp_name,
                    noise_profile=noise_prof,
                )
                if len(x_h) > 0:
                    xs.append(x_h)
                    ys.append(y_h)
                    metas.extend(m_h)
            if xs:
                raw_windows[sp_name] = (np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), metas)
            else:
                raw_windows[sp_name] = (
                    np.empty((0, 1, window_length), dtype=np.float32),
                    np.empty((0, len(app_cols), window_length), dtype=np.float32),
                    [],
                )
        else:
            raw_windows[sp_name] = create_windows_from_dataframe(
                sp_df,
                appliance_columns=app_cols,
                window_length=window_length,
                stride=stride,
                mode=mode,
                source_dataset=ds.name,
                data_origin=ds.data_origin,
                sampling_seconds=sampling_seconds,
                split_name=sp_name,
                noise_profile=noise_prof,
            )

    X_train_raw, Y_train_raw, train_meta = raw_windows["train"]
    if len(X_train_raw) == 0:
        raise ValueError("No training windows could be generated; increase dataset duration or reduce window_length.")

    if augment_train:
        X_train_raw, Y_train_raw = augment_training_windows(X_train_raw, Y_train_raw, seed=seed)

    # Fit normalizer ONLY on training windows
    normalizer = NILMNormalizer(method=normalization_method).fit(X_train_raw, Y_train_raw)
    win_root = settings.windows_data_path / dataset_id
    norm_path = win_root / "normalizer.json"
    normalizer.save(norm_path)

    if progress_callback:
        progress_callback(65.0)

    split_sizes: Dict[str, int] = {}
    train_npz_path = win_root / "train" / "windows.npz"
    for sp_name in ("train", "validation", "test"):
        x_raw, y_raw, meta = raw_windows[sp_name]
        if len(x_raw) > 0:
            x_norm = normalizer.transform_x(x_raw)
            y_norm = normalizer.transform_y(y_raw)
        else:
            x_norm, y_norm = x_raw, y_raw
        export_window_split(win_root / sp_name, x_norm, y_norm, app_cols, meta)
        split_sizes[sp_name] = int(len(x_norm))

    manifest_path = settings.metadata_path / f"{dataset_id}_manifest.json"
    manifest = write_dataset_manifest(
        manifest_path=manifest_path,
        dataset_id=dataset_id,
        version=ds.version,
        data_source=ds.source_type,
        data_origin=ds.data_origin,
        household_count=len(ds.household_identifiers or []),
        sample_count=int(len(processed_df)),
        appliances=app_cols,
        sampling_seconds=sampling_seconds,
        window_length=window_length,
        stride=stride,
        noise_config=noise_prof,
        normalization_method=normalization_method,
        split_sizes=split_sizes,
        seed=seed,
        primary_artifact_path=train_npz_path,
    )

    ds.processing_status = "model_ready"
    ds.metadata_json = {
        **(ds.metadata_json or {}),
        "windows_dir": str(win_root),
        "normalizer_path": str(norm_path),
        "manifest_path": str(manifest_path),
        "window_length": window_length,
        "stride": stride,
        "sampling_seconds": sampling_seconds,
        "normalization_method": normalization_method,
        "mode": mode,
        "transformations": transformations,
        "split_sizes": split_sizes,
    }

    ver_row = DatasetVersion(
        id=f"ver_{uuid.uuid4().hex[:8]}",
        dataset_id=dataset_id,
        version="1.0.0",
        manifest_path=str(manifest_path),
        checksum=manifest["checksum_sha256"] or compute_sha256(norm_path),
        sample_count=sum(split_sizes.values()),
        window_length=window_length,
        normalization_method=normalization_method,
    )
    db.add(ver_row)
    db.commit()

    if progress_callback:
        progress_callback(100.0)

    return {
        "dataset_id": dataset_id,
        "output_path": str(win_root),
        "windows_dir": str(win_root),
        "normalizer_path": str(norm_path),
        "manifest_path": str(manifest_path),
        "split_sizes": split_sizes,
    }
