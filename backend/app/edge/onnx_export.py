"""PyTorch to ONNX export and validation for NEURAWATT Edge AI deployment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import onnx
import onnxruntime as ort
import torch

from app.models.model_registry import load_model_from_checkpoint


def export_model_to_onnx(
    checkpoint_path: Path,
    onnx_output_path: Path,
    dynamic_batch: bool = True,
    opset_version: int = 17,
) -> Dict[str, Any]:
    """Export a trained PyTorch NILM checkpoint to FP32 ONNX and validate."""
    model, payload = load_model_from_checkpoint(checkpoint_path, device="cpu")
    cfg = payload["model_config"]
    window_length = int(cfg.get("window_length", 99))
    in_channels = int(cfg.get("in_channels", 1))

    dummy_input = torch.randn(1, in_channels, window_length, dtype=torch.float32)
    onnx_output_path.parent.mkdir(parents=True, exist_ok=True)

    dynamic_axes = {"input": {0: "batch_size"}, "output": {0: "batch_size"}} if dynamic_batch else None
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_output_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_output_path))
    onnx.checker.check_model(onnx_model)

    # Verify numerical parity with ONNX Runtime
    sess = ort.InferenceSession(str(onnx_output_path), providers=["CPUExecutionProvider"])
    test_np = dummy_input.numpy()
    with torch.no_grad():
        pt_out = model(dummy_input).numpy()
    ort_out = sess.run(["output"], {"input": test_np})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    meta = {
        "model_config": cfg,
        "appliance_names": payload.get("appliance_names", []),
        "input_shape": [1, in_channels, window_length],
        "output_shape": list(ort_out.shape),
        "opset_version": opset_version,
        "dynamic_batch": dynamic_batch,
        "onnx_size_bytes": onnx_output_path.stat().st_size,
        "pytorch_vs_onnx_max_abs_diff": round(max_abs_diff, 7),
        "arm_npu_hardware_tested": False,
    }
    meta_path = onnx_output_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
