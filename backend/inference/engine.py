"""Central NILM inference & evaluation engine for NEURAWATT."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.config import APPLIANCE_CATALOG, APPLIANCE_KEYS, MODELS_DIR
from backend.data_processing.preprocessor import create_sliding_windows, normalize_signal
from backend.models.nilm_architectures import (
    ONNXRUNTIME_AVAILABLE,
    TORCH_AVAILABLE,
    get_runtime_capabilities,
)


@dataclass
class InferenceResult:
    predictions_df: pd.DataFrame
    mode: str
    is_demo: bool
    model_available: bool
    status_label: str
    latency_ms: Optional[float]
    last_inference_ts: str
    window_size: int
    normalization: str
    metrics: Optional[Dict[str, Any]] = None


def _compute_evaluation_metrics(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Compute real MAE and MSE only for appliances that have ground-truth columns."""
    per_appliance: List[Dict[str, Any]] = []
    all_abs_err: List[np.ndarray] = []
    all_sq_err: List[np.ndarray] = []

    for key in APPLIANCE_KEYS:
        gt_col = f"gt_{key}"
        if gt_col in df.columns and key in df.columns:
            valid = df[[gt_col, key]].dropna()
            if len(valid) == 0:
                continue
            err = valid[key].to_numpy(dtype=float) - valid[gt_col].to_numpy(dtype=float)
            mae = float(np.mean(np.abs(err)))
            mse = float(np.mean(err ** 2))
            rmse = float(np.sqrt(mse))
            per_appliance.append(
                {
                    "appliance_key": key,
                    "appliance_name": APPLIANCE_CATALOG[key]["name"],
                    "mae_w": round(mae, 2),
                    "mse_w2": round(mse, 2),
                    "rmse_w": round(rmse, 2),
                    "samples": int(len(valid)),
                }
            )
            all_abs_err.append(np.abs(err))
            all_sq_err.append(err ** 2)

    if not per_appliance:
        return None

    overall_mae = float(np.mean(np.concatenate(all_abs_err)))
    overall_mse = float(np.mean(np.concatenate(all_sq_err)))
    return {
        "overall_mae_w": round(overall_mae, 2),
        "overall_mse_w2": round(overall_mse, 2),
        "overall_rmse_w": round(float(np.sqrt(overall_mse)), 2),
        "per_appliance": per_appliance,
    }


def _demo_disaggregate_aggregate_only(df: pd.DataFrame) -> pd.DataFrame:
    """Create illustrative demonstration appliance curves from aggregate power.

    Used ONLY in Demonstration Mode when an uploaded CSV has aggregate power
    without pre-computed appliance columns and no trained model is loaded.
    """
    out = df.copy()
    agg = out["aggregate_power_w"].to_numpy(dtype=float)
    hours = pd.to_datetime(out["timestamp"]).dt.hour.to_numpy(dtype=float)

    # Time-of-day illustrative weights (NOT a trained ML prediction)
    weights = {
        "refrigerator": np.full_like(agg, 150.0),
        "air_conditioner": np.where((hours >= 13) & (hours <= 17) | (hours >= 22) | (hours <= 5), 1100.0, 5.0),
        "washing_machine": np.where((hours >= 8) & (hours < 9), 380.0, 2.0),
        "television": np.where((hours >= 19) & (hours <= 22), 115.0, 4.0),
        "lighting": np.where((hours >= 18) & (hours <= 23) | ((hours >= 5) & (hours < 7)), 140.0, 0.0),
        "microwave": np.where((hours == 8) | (hours == 20), 160.0, 2.0),
        "water_heater": np.where((hours >= 6) & (hours < 7), 700.0, 0.0),
        "other_loads": np.full_like(agg, 95.0),
    }
    total_w = sum(weights.values())
    total_w = np.where(total_w <= 0, 1.0, total_w)

    for key in APPLIANCE_KEYS:
        out[key] = np.round(agg * (weights[key] / total_w), 2)
    return out


class NILMInferenceEngine:
    """Unified inference interface for Demonstration, PyTorch, and ONNX models."""

    def __init__(self) -> None:
        self.onnx_int8_path = MODELS_DIR / "nilm_cnn1d_int8.onnx"
        self.onnx_fp32_path = MODELS_DIR / "nilm_cnn1d_fp32.onnx"
        self.torch_cnn_path = MODELS_DIR / "nilm_cnn1d.pt"
        self.torch_ae_path = MODELS_DIR / "nilm_ae.pt"

    def get_model_status(self, requested_backend: str = "demo") -> Dict[str, Any]:
        """Inspect model weight availability and runtime readiness."""
        caps = get_runtime_capabilities()
        weights_status = {
            "onnx_int8": self.onnx_int8_path.exists(),
            "onnx_fp32": self.onnx_fp32_path.exists(),
            "pytorch_cnn": self.torch_cnn_path.exists(),
            "pytorch_ae": self.torch_ae_path.exists(),
        }
        has_onnx_int8 = weights_status["onnx_int8"] and ONNXRUNTIME_AVAILABLE
        has_onnx_fp32 = weights_status["onnx_fp32"] and ONNXRUNTIME_AVAILABLE
        has_pytorch = weights_status["pytorch_cnn"] and TORCH_AVAILABLE

        active_available = (
            (requested_backend == "onnx_int8" and has_onnx_int8)
            or (requested_backend == "onnx_fp32" and has_onnx_fp32)
            or (requested_backend == "pytorch" and has_pytorch)
        )

        return {
            **caps,
            "requested_backend": requested_backend,
            "weights_present": weights_status,
            "model_available": active_available,
            "status_label": "CONNECTED" if active_available else "DEMO MODE (No Trained Weights Loaded)",
            "weights_dir": str(MODELS_DIR),
        }

    def run(
        self,
        df: pd.DataFrame,
        requested_backend: str = "demo",
        window_size: int = 59,
        normalization: str = "zscore",
    ) -> InferenceResult:
        """Run NILM disaggregation on a cleaned DataFrame."""
        status = self.get_model_status(requested_backend)
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        t0 = time.perf_counter()

        # Real ONNX inference path (when weights & onnxruntime are installed)
        if status["model_available"] and requested_backend in ("onnx_int8", "onnx_fp32"):
            import onnxruntime as ort

            model_path = self.onnx_int8_path if requested_backend == "onnx_int8" else self.onnx_fp32_path
            normed, _ = normalize_signal(df["aggregate_power_w"].to_numpy(), method=normalization)  # type: ignore[arg-type]
            windows = create_sliding_windows(normed, window_size=window_size)
            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name
            preds = session.run(None, {input_name: windows[:, np.newaxis, :]})[0]
            out = df.copy()
            for idx, key in enumerate(APPLIANCE_KEYS):
                out[key] = np.round(np.clip(preds[:, idx], 0.0, None), 2)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return InferenceResult(
                predictions_df=out,
                mode=requested_backend,
                is_demo=False,
                model_available=True,
                status_label=f"CONNECTED ({requested_backend.upper()})",
                latency_ms=latency_ms,
                last_inference_ts=now_iso,
                window_size=window_size,
                normalization=normalization,
                metrics=_compute_evaluation_metrics(out),
            )

        # Real PyTorch inference path (when weights & torch are installed)
        if status["model_available"] and requested_backend == "pytorch":
            import torch
            from backend.models.nilm_architectures import CNN1DDisaggregator, DenoisingAutoencoder1D

            normed, _ = normalize_signal(df["aggregate_power_w"].to_numpy(), method=normalization)  # type: ignore[arg-type]
            windows = create_sliding_windows(normed, window_size=window_size)
            tensor_x = torch.from_numpy(windows[:, np.newaxis, :])

            cnn = CNN1DDisaggregator(window_size=window_size, num_appliances=len(APPLIANCE_KEYS))
            cnn.load_state_dict(torch.load(self.torch_cnn_path, map_location="cpu", weights_only=True))
            cnn.eval()

            if self.torch_ae_path.exists():
                ae = DenoisingAutoencoder1D(window_size=window_size)
                ae.load_state_dict(torch.load(self.torch_ae_path, map_location="cpu", weights_only=True))
                ae.eval()
                with torch.no_grad():
                    tensor_x = ae(tensor_x)

            with torch.no_grad():
                preds = cnn(tensor_x).numpy()

            out = df.copy()
            for idx, key in enumerate(APPLIANCE_KEYS):
                out[key] = np.round(np.clip(preds[:, idx], 0.0, None), 2)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return InferenceResult(
                predictions_df=out,
                mode="pytorch",
                is_demo=False,
                model_available=True,
                status_label="CONNECTED (PYTORCH)",
                latency_ms=latency_ms,
                last_inference_ts=now_iso,
                window_size=window_size,
                normalization=normalization,
                metrics=_compute_evaluation_metrics(out),
            )

        # Demonstration Mode fallback (explicitly labeled)
        if all(key in df.columns for key in APPLIANCE_KEYS):
            out = df.copy()
        else:
            out = _demo_disaggregate_aggregate_only(df)

        return InferenceResult(
            predictions_df=out,
            mode="demo",
            is_demo=True,
            model_available=False,
            status_label="DEMO MODE (No Trained Weights Loaded)",
            latency_ms=None,
            last_inference_ts=now_iso,
            window_size=window_size,
            normalization=normalization,
            metrics=_compute_evaluation_metrics(out),
        )
