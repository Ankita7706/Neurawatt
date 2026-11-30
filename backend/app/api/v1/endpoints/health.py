"""Health and system readiness endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.models import Dataset, Model
from app.database.session import get_db
from app.schemas.appliance import get_appliance_registry
from app.tasks.manager import get_task_manager

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> dict:
    """Return backend status, dataset availability, and model readiness."""
    settings = get_settings()
    datasets = db.query(Dataset).all()
    models = db.query(Model).all()
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "version": settings.version,
        "system_ready": True,
        "available_datasets": [
            {
                "id": d.id,
                "name": d.name,
                "source_type": d.source_type,
                "data_origin": d.data_origin,
                "processing_status": d.processing_status,
            }
            for d in datasets
        ],
        "model_availability": {
            "trained_models_count": len(models),
            "models": [{"id": m.id, "name": m.name, "architecture": m.architecture} for m in models],
        },
        "supported_appliances_count": len(get_appliance_registry().canonical_names()),
        "active_tasks": len(get_task_manager().list_tasks()),
    }


@router.get("/tasks/{task_id}")
def get_task_status(task_id: str) -> dict:
    """Retrieve background task status and progress."""
    info = get_task_manager().get(task_id)
    if info is None:
        return {"task_id": task_id, "status": "NotFound"}
    return info.to_dict()
