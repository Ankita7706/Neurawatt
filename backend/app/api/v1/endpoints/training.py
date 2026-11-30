"""Model training and evaluation endpoints for NEURAWATT."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.models import Model, ModelMetrics
from app.database.session import SessionLocal, get_db
from app.schemas.training import TrainModelRequest
from app.services.training_service import evaluate_existing_model, train_and_register_model
from app.tasks.manager import get_task_manager

router = APIRouter(prefix="/models", tags=["models"])


def _serialize_model(m: Model) -> dict:
    return {
        "id": m.id,
        "name": m.name,
        "version": m.version,
        "architecture": m.architecture,
        "dataset_id": m.dataset_id,
        "target_appliances": m.target_appliances,
        "window_length": m.window_length,
        "sampling_seconds": m.sampling_seconds,
        "normalization_method": m.normalization_method,
        "status": m.status,
        "created_at": m.created_at.isoformat() if m.created_at else None,
    }


@router.post("/train")
def train_model(req: TrainModelRequest, db: Session = Depends(get_db)) -> dict:
    if req.run_in_background:
        def _bg(progress_cb):
            bg_db = SessionLocal()
            try:
                return train_and_register_model(
                    db=bg_db,
                    dataset_id=req.dataset_id,
                    architecture=req.architecture,
                    model_name=req.model_name,
                    epochs=req.epochs,
                    batch_size=req.batch_size,
                    learning_rate=req.learning_rate,
                    selected_appliances=req.selected_appliances,
                    seed=req.seed,
                    progress_callback=progress_cb,
                )
            finally:
                bg_db.close()

        task = get_task_manager().submit("train_model", _bg)
        return {"status": "accepted", "task": task.to_dict()}

    try:
        res = train_and_register_model(
            db=db,
            dataset_id=req.dataset_id,
            architecture=req.architecture,
            model_name=req.model_name,
            epochs=req.epochs,
            batch_size=req.batch_size,
            learning_rate=req.learning_rate,
            selected_appliances=req.selected_appliances,
            seed=req.seed,
        )
        return {
            "status": "trained",
            "model_id": res["model_id"],
            "epochs_completed": res["epochs_completed"],
            "best_val_loss": res["best_val_loss"],
            "evaluation": res["evaluation"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("")
def list_models(db: Session = Depends(get_db)) -> dict:
    rows = db.query(Model).order_by(Model.created_at.desc()).all()
    return {"models": [_serialize_model(m) for m in rows]}


@router.get("/{model_id}")
def get_model(model_id: str, db: Session = Depends(get_db)) -> dict:
    m = db.query(Model).filter(Model.id == model_id).first()
    if m is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
    return _serialize_model(m)


@router.get("/{model_id}/metrics")
def get_model_metrics(model_id: str, db: Session = Depends(get_db)) -> dict:
    m = db.query(Model).filter(Model.id == model_id).first()
    if m is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
    metrics = db.query(ModelMetrics).filter(ModelMetrics.model_id == model_id).order_by(ModelMetrics.created_at.desc()).all()
    if not metrics:
        return {"model_id": model_id, "status": "not_evaluated", "metrics": []}
    return {
        "model_id": model_id,
        "status": "evaluated",
        "metrics": [
            {
                "id": met.id,
                "split": met.split,
                "mae_watts": met.mae_watts,
                "mse_watts2": met.mse_watts2,
                "rmse_watts": met.rmse_watts,
                "per_appliance": met.per_appliance_json,
                "baseline_comparison": met.baseline_comparison_json,
            }
            for met in metrics
        ],
    }


@router.post("/{model_id}/evaluate")
def evaluate_model_endpoint(model_id: str, db: Session = Depends(get_db)) -> dict:
    try:
        res = evaluate_existing_model(db=db, model_id=model_id)
        return {"model_id": model_id, "evaluation": res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
