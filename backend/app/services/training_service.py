"""Model training and evaluation orchestration service."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.data.datasets.data_module import NILMDataModule
from app.data.preprocessing.normalization import NILMNormalizer
from app.database.models import Dataset, Model, ModelMetrics
from app.models.model_registry import build_nilm_model, load_model_from_checkpoint
from app.training.evaluator import evaluate_nilm_model
from app.training.trainer import train_nilm_model


def train_and_register_model(
    db: Session,
    dataset_id: str,
    architecture: str = "cnn1d",
    model_name: Optional[str] = None,
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    selected_appliances: Optional[List[str]] = None,
    seed: int = 42,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> Dict[str, Any]:
    """Train a 1D-CNN or Autoencoder-CNN model on a prepared dataset and evaluate on test split."""
    settings = get_settings()
    ds = db.query(Dataset).filter(Dataset.id == dataset_id).first()
    if ds is None:
        raise ValueError(f"Dataset '{dataset_id}' not found.")

    ds_meta = ds.metadata_json or {}
    windows_dir_str = ds_meta.get("windows_dir")
    norm_path_str = ds_meta.get("normalizer_path")
    if not windows_dir_str or not norm_path_str:
        raise ValueError(f"Dataset '{dataset_id}' has not been processed/windowed yet.")

    windows_dir = Path(windows_dir_str)
    norm_path = Path(norm_path_str)
    window_length = int(ds_meta.get("window_length", settings.default_window_length))
    sampling_seconds = int(ds_meta.get("sampling_seconds", settings.default_sampling_seconds))
    mode = str(ds_meta.get("mode", "seq2seq"))

    dm = NILMDataModule(
        windows_dir=windows_dir,
        batch_size=batch_size,
        selected_appliances=selected_appliances,
        seed=seed,
    )
    dm.setup()
    appliance_names = dm.appliance_names

    model_id = f"mdl_{architecture}_{uuid.uuid4().hex[:8]}"
    ckpt_path = settings.checkpoints_path / f"{model_id}.pt"

    model = build_nilm_model(
        {
            "architecture": architecture,
            "num_appliances": len(appliance_names),
            "window_length": window_length,
            "mode": mode,
        }
    )

    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()
    test_loader = dm.test_dataloader()

    train_res = train_nilm_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        appliance_names=appliance_names,
        checkpoint_path=ckpt_path,
        epochs=epochs,
        learning_rate=learning_rate,
        device=settings.device,
        seed=seed,
        progress_callback=progress_callback,
        extra_metadata={"dataset_id": dataset_id, "normalizer_path": str(norm_path)},
    )

    # Reload best checkpoint for honest held-out test evaluation
    best_model, _ = load_model_from_checkpoint(ckpt_path, device=settings.device)
    normalizer = NILMNormalizer.load(norm_path)

    eval_loader = test_loader if test_loader is not None else val_loader
    eval_res: Dict[str, Any] = {}
    if eval_loader is not None:
        eval_res = evaluate_nilm_model(
            model=best_model,
            test_loader=eval_loader,
            normalizer=normalizer,
            appliance_names=appliance_names,
            train_loader=train_loader,
            report_dir=settings.reports_path,
            model_id=model_id,
            train_losses=train_res.train_losses,
            val_losses=train_res.val_losses,
            device=settings.device,
        )

    mdl_row = Model(
        id=model_id,
        name=model_name or f"neurawatt_{architecture}",
        version="1.0.0",
        architecture=architecture,
        dataset_id=dataset_id,
        target_appliances=appliance_names,
        window_length=window_length,
        sampling_seconds=sampling_seconds,
        normalization_method=normalizer.method,
        normalization_params_path=str(norm_path),
        checkpoint_path=str(ckpt_path),
        status="trained",
    )
    db.add(mdl_row)

    if eval_res:
        overall = eval_res["metrics"]["overall"]
        db.add(
            ModelMetrics(
                id=f"met_{uuid.uuid4().hex[:8]}",
                model_id=model_id,
                split="test" if test_loader is not None else "validation",
                mae_watts=overall["mae_watts"],
                mse_watts2=overall["mse_watts2"],
                rmse_watts=overall["rmse_watts"],
                per_appliance_json=eval_res["metrics"]["per_appliance"],
                baseline_comparison_json=eval_res["baseline_comparison"],
                report_path=eval_res.get("plots", {}).get("report_json"),
            )
        )

    db.commit()
    return {
        "model_id": model_id,
        "output_path": str(ckpt_path),
        "epochs_completed": train_res.epochs_completed,
        "best_val_loss": train_res.best_val_loss,
        "evaluation": eval_res,
    }


def evaluate_existing_model(db: Session, model_id: str) -> Dict[str, Any]:
    """Run evaluation on a previously trained model against its dataset's test split."""
    settings = get_settings()
    mdl = db.query(Model).filter(Model.id == model_id).first()
    if mdl is None:
        raise ValueError(f"Model '{model_id}' not found.")
    if not mdl.dataset_id:
        raise ValueError(f"Model '{model_id}' has no associated dataset_id.")

    ds = db.query(Dataset).filter(Dataset.id == mdl.dataset_id).first()
    if ds is None or not (ds.metadata_json or {}).get("windows_dir"):
        raise ValueError(f"Prepared windows for dataset '{mdl.dataset_id}' not found.")

    windows_dir = Path(ds.metadata_json["windows_dir"])
    dm = NILMDataModule(windows_dir=windows_dir, batch_size=32, selected_appliances=mdl.target_appliances)
    dm.setup()
    test_loader = dm.test_dataloader() or dm.val_dataloader()
    if test_loader is None:
        raise ValueError("No validation or test split available for evaluation.")

    model, _ = load_model_from_checkpoint(Path(mdl.checkpoint_path), device=settings.device)
    normalizer = NILMNormalizer.load(Path(mdl.normalization_params_path))
    return evaluate_nilm_model(
        model=model,
        test_loader=test_loader,
        normalizer=normalizer,
        appliance_names=list(mdl.target_appliances),
        train_loader=dm.train_dataloader(),
        report_dir=settings.reports_path,
        model_id=model_id,
        device=settings.device,
    )
