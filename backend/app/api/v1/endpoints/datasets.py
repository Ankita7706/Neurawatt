"""Dataset management endpoints for NEURAWATT."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.data.adapters.tabular_utils import standardize_nilm_dataframe
from app.database.models import Dataset, DatasetQualityReport
from app.database.session import SessionLocal, get_db
from app.schemas.dataset import (
    DatasetIngestRequest,
    DatasetProcessRequest,
    DatasetValidateRequest,
    SyntheticGenerateRequest,
)
from app.services.dataset_service import (
    generate_and_register_synthetic_dataset,
    ingest_local_dataset,
    process_and_window_dataset,
)
from app.tasks.manager import get_task_manager

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _serialize_dataset(d: Dataset) -> dict:
    return {
        "id": d.id,
        "name": d.name,
        "version": d.version,
        "source_type": d.source_type,
        "data_origin": d.data_origin,
        "source_url": d.source_url,
        "sampling_frequency_hz": d.sampling_frequency_hz,
        "measurement_units": d.measurement_units,
        "download_status": d.download_status,
        "processing_status": d.processing_status,
        "quality_status": d.quality_status,
        "appliance_availability": d.appliance_availability,
        "household_identifiers": d.household_identifiers,
        "created_at": d.created_at.isoformat() if d.created_at else None,
    }


@router.get("")
def list_datasets(db: Session = Depends(get_db)) -> dict:
    rows = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    return {"datasets": [_serialize_dataset(d) for d in rows]}


@router.get("/{dataset_id}")
def get_dataset(dataset_id: str, db: Session = Depends(get_db)) -> dict:
    d = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if d is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    data = _serialize_dataset(d)
    data["metadata"] = {
        k: v
        for k, v in (d.metadata_json or {}).items()
        if not str(k).endswith("_path") and k != "windows_dir"
    }
    return data


@router.post("/ingest")
def ingest_dataset(req: DatasetIngestRequest, db: Session = Depends(get_db)) -> dict:
    try:
        ds = ingest_local_dataset(
            db=db,
            source_type=req.source_type,
            relative_path=req.relative_path,
            household_id=req.household_id,
            resample_seconds=req.resample_seconds,
        )
        return {"status": "ingested", "dataset": _serialize_dataset(ds)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/generate-synthetic")
def generate_synthetic(req: SyntheticGenerateRequest, db: Session = Depends(get_db)) -> dict:
    if req.run_in_background:
        def _bg(progress_cb):
            bg_db = SessionLocal()
            try:
                return generate_and_register_synthetic_dataset(
                    db=bg_db,
                    name=req.name,
                    household_profile=req.household_profile,
                    scenario_type=req.scenario_type,
                    household_count=req.household_count,
                    duration_seconds=req.duration_seconds,
                    sampling_seconds=req.sampling_seconds,
                    noise_level=req.noise_level,
                    appliances=req.appliances,
                    seed=req.seed,
                    progress_callback=progress_cb,
                )
            finally:
                bg_db.close()

        task = get_task_manager().submit("generate_synthetic", _bg)
        return {"status": "accepted", "task": task.to_dict()}

    try:
        res = generate_and_register_synthetic_dataset(
            db=db,
            name=req.name,
            household_profile=req.household_profile,
            scenario_type=req.scenario_type,
            household_count=req.household_count,
            duration_seconds=req.duration_seconds,
            sampling_seconds=req.sampling_seconds,
            noise_level=req.noise_level,
            appliances=req.appliances,
            seed=req.seed,
        )
        return {"status": "generated", "dataset_id": res["dataset_id"], "sample_count": res["sample_count"], "appliances": res["appliances"], "validation_passed": res["validation_passed"]}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/validate")
def validate_dataset(req: DatasetValidateRequest, db: Session = Depends(get_db)) -> dict:
    d = db.query(Dataset).filter(Dataset.id == req.dataset_id).first()
    if d is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{req.dataset_id}' not found.")
    path = Path(d.file_location)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset artifact missing on disk.")
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    _, _, report = standardize_nilm_dataframe(df, appliance_cols=list(d.appliance_availability or []))
    d.quality_status = "validated" if report.valid_rows > 0 else "invalid"
    db.commit()
    return {"dataset_id": d.id, "quality_report": report.to_dict()}


@router.post("/process")
def process_dataset(req: DatasetProcessRequest, db: Session = Depends(get_db)) -> dict:
    if req.run_in_background:
        def _bg(progress_cb):
            bg_db = SessionLocal()
            try:
                return process_and_window_dataset(
                    db=bg_db,
                    dataset_id=req.dataset_id,
                    sampling_seconds=req.sampling_seconds,
                    window_length=req.window_length,
                    stride=req.stride,
                    normalization_method=req.normalization_method,
                    mode=req.mode,
                    augment_train=req.augment_train,
                    seed=req.seed,
                    progress_callback=progress_cb,
                )
            finally:
                bg_db.close()

        task = get_task_manager().submit("process_dataset", _bg)
        return {"status": "accepted", "task": task.to_dict()}

    try:
        res = process_and_window_dataset(
            db=db,
            dataset_id=req.dataset_id,
            sampling_seconds=req.sampling_seconds,
            window_length=req.window_length,
            stride=req.stride,
            normalization_method=req.normalization_method,
            mode=req.mode,
            augment_train=req.augment_train,
            seed=req.seed,
        )
        return {
            "status": "processed",
            "dataset_id": res["dataset_id"],
            "split_sizes": res["split_sizes"],
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{dataset_id}/report")
def get_dataset_report(dataset_id: str, db: Session = Depends(get_db)) -> dict:
    d = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if d is None:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    qr = db.query(DatasetQualityReport).filter(DatasetQualityReport.dataset_id == dataset_id).order_by(DatasetQualityReport.created_at.desc()).first()
    report_data = None
    if qr and qr.report_file_path and Path(qr.report_file_path).exists():
        report_data = json.loads(Path(qr.report_file_path).read_text(encoding="utf-8"))
    elif qr:
        report_data = {
            "total_rows": qr.total_rows,
            "valid_rows": qr.valid_rows,
            "invalid_rows": qr.invalid_rows,
            "warnings": qr.warnings_json,
            "cleaning_actions": qr.cleaning_actions_json,
        }
    return {
        "dataset_id": dataset_id,
        "quality_status": d.quality_status,
        "processing_status": d.processing_status,
        "quality_report": report_data,
        "transformations": (d.metadata_json or {}).get("transformations", []),
    }
