"""Benchmarking FP32 vs INT8 ONNX NILM models (size, latency, memory, accuracy)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort
import psutil

from app.data.preprocessing.normalization import NILMNormalizer
from app.training.metrics import compute_regression_and_state_metrics


def _benchmark_session(onnx_path: Path, x_sample: np.ndarray, runs: int = 30) -> Dict[str, Any]:
    proc = psutil.Process(os.getpid())
    mem_before = proc.memory_info().rss
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    # Warmup
    for _ in range(3):
        sess.run(["output"], {"input": x_sample[:1]})

    latencies_ms: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(["output"], {"input": x_sample})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    preds = sess.run(["output"], {"input": x_sample})[0]
    mem_after = proc.memory_info().rss
    return {
        "size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "rss_delta_mb": round((mem_after - mem_before) / (1024.0 * 1024.0), 3),
        "predictions": preds,
    }


def benchmark_fp32_vs_int8(
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    X_test_norm: np.ndarray,
    Y_test_watts: Optional[np.ndarray] = None,
    normalizer: Optional[NILMNormalizer] = None,
    appliance_names: Optional[List[str]] = None,
    runs: int = 30,
) -> Dict[str, Any]:
    """Compare FP32 and INT8 ONNX models on size, CPU latency, and accuracy degradation."""
    x_in = X_test_norm.astype(np.float32)
    fp32_res = _benchmark_session(fp32_onnx_path, x_in, runs=runs)
    int8_res = _benchmark_session(int8_onnx_path, x_in, runs=runs)

    result: Dict[str, Any] = {
        "hardware_target": "host_cpu_onnxruntime (ARM/NPU not tested on hardware)",
        "num_test_windows": int(len(x_in)),
        "fp32": {k: v for k, v in fp32_res.items() if k != "predictions"},
        "int8": {k: v for k, v in int8_res.items() if k != "predictions"},
    }

    if Y_test_watts is not None and normalizer is not None and appliance_names:
        fp32_watts = normalizer.inverse_transform_y(fp32_res["predictions"])
        int8_watts = normalizer.inverse_transform_y(int8_res["predictions"])
        fp32_m = compute_regression_and_state_metrics(Y_test_watts, fp32_watts, appliance_names)["overall"]
        int8_m = compute_regression_and_state_metrics(Y_test_watts, int8_watts, appliance_names)["overall"]
        result["accuracy_comparison"] = {
            "fp32_mae_watts": fp32_m["mae_watts"],
            "int8_mae_watts": int8_m["mae_watts"],
            "mae_degradation_watts": round(int8_m["mae_watts"] - fp32_m["mae_watts"], 4),
            "fp32_rmse_watts": fp32_m["rmse_watts"],
            "int8_rmse_watts": int8_m["rmse_watts"],
        }

    return result
