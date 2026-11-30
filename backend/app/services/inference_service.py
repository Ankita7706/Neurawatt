"""Inference service for appliance disaggregation from aggregate power series."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.data.preprocessing.normalization import NILMNormalizer
from app.database.models import InferenceRecord, Model
from app.models.model_registry import load_model_from_checkpoint


def run_disaggregation_inference(
    db: Session,
    aggregate_power_watts: List[float],
    sampling_rate_hz: Optional[float] = None,
    model_id: Optional[str] = None,
    appliances: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Disaggregate aggregate household power into per-appliance Watts predictions."""
    settings = get_settings()

    if model_id:
        mdl = db.query(Model).filter(Model.id == model_id).first()
    else:
        mdl = db.query(Model).order_by(Model.created_at.desc()).first()

    if mdl is None:
        return {
            "status": "not_trained",
            "message": "No trained NILM model is available. Train a model via POST /api/v1/models/train first.",
            "model_metadata": None,
            "aggregate_input_watts": aggregate_power_watts,
            "predictions": {},
        }

    ckpt_path = Path(mdl.checkpoint_path)
    norm_path = Path(mdl.normalization_params_path) if mdl.normalization_params_path else None
    if not ckpt_path.exists() or norm_path is None or not norm_path.exists():
        return {
            "status": "artifact_missing",
            "message": f"Model '{mdl.id}' checkpoint or normalizer file is missing.",
            "model_metadata": {"model_id": mdl.id, "architecture": mdl.architecture},
            "aggregate_input_watts": aggregate_power_watts,
            "predictions": {},
        }

    model, _ = load_model_from_checkpoint(ckpt_path, device=settings.device)
    normalizer = NILMNormalizer.load(norm_path)
    target_apps = list(mdl.target_appliances)
    w_len = int(mdl.window_length)

    agg = np.asarray(aggregate_power_watts, dtype=np.float32)
    orig_len = len(agg)

    # Pad if input is shorter than model window_length
    padded = False
    if orig_len < w_len:
        pad_width = w_len - orig_len
        agg_work = np.pad(agg, (0, pad_width), mode="edge")
        padded = True
    else:
        agg_work = agg

    # Sliding window overlap-average inference
    stride = max(1, w_len // 4)
    starts = list(range(0, len(agg_work) - w_len + 1, stride))
    if starts[-1] != len(agg_work) - w_len:
        starts.append(len(agg_work) - w_len)

    windows = np.stack([agg_work[s : s + w_len][np.newaxis, :] for s in starts], axis=0)
    x_norm = normalizer.transform_x(windows)

    with torch.no_grad():
        preds_norm = model(torch.as_tensor(x_norm, dtype=torch.float32, device=settings.device)).cpu().numpy()

    preds_watts = normalizer.inverse_transform_y(preds_norm)  # [B, A, W] or [B, A]

    n_apps = len(target_apps)
    recon = np.zeros((n_apps, len(agg_work)), dtype=np.float64)
    counts = np.zeros(len(agg_work), dtype=np.float64)

    if preds_watts.ndim == 3:
        for b_idx, s in enumerate(starts):
            recon[:, s : s + w_len] += preds_watts[b_idx]
            counts[s : s + w_len] += 1.0
        recon /= np.maximum(counts, 1.0)
    else:
        # seq2point fallback
        mid = w_len // 2
        for b_idx, s in enumerate(starts):
            recon[:, s + mid] += preds_watts[b_idx]
            counts[s + mid] += 1.0
        recon /= np.maximum(counts, 1.0)

    recon = recon[:, :orig_len]

    selected = set(appliances) if appliances else set(target_apps)
    predictions: Dict[str, List[float]] = {}
    app_summary: Dict[str, Dict[str, float]] = {}

    dt_sec = (1.0 / sampling_rate_hz) if (sampling_rate_hz and sampling_rate_hz > 0) else float(mdl.sampling_seconds)
    for idx, app in enumerate(target_apps):
        if app not in selected:
            continue
        vals = np.round(np.clip(recon[idx], 0.0, None), 2).tolist()
        predictions[app] = vals
        mean_w = float(np.mean(vals)) if vals else 0.0
        energy_kwh = float(np.sum(vals) * (dt_sec / 3600.0) / 1000.0)
        app_summary[app] = {"mean_watts": round(mean_w, 2), "energy_kwh": round(energy_kwh, 5)}

    total_kwh = float(np.sum(agg) * (dt_sec / 3600.0) / 1000.0)

    db.add(
        InferenceRecord(
            id=f"inf_{uuid.uuid4().hex[:8]}",
            model_id=mdl.id,
            mode="ai_model",
            sample_count=orig_len,
            sampling_rate_hz=1.0 / dt_sec,
            total_energy_kwh=round(total_kwh, 5),
            appliance_summary_json=app_summary,
        )
    )
    db.commit()

    return {
        "status": "ok",
        "message": "Disaggregation completed using trained AI model." + (" (Input edge-padded to window_length.)" if padded else ""),
        "model_metadata": {
            "model_id": mdl.id,
            "name": mdl.name,
            "architecture": mdl.architecture,
            "window_length": w_len,
            "sampling_seconds": mdl.sampling_seconds,
        },
        "aggregate_input_watts": [round(float(v), 2) for v in agg.tolist()],
        "predictions": predictions,
        "appliance_summary": app_summary,
        "total_energy_kwh": round(total_kwh, 5),
    }
