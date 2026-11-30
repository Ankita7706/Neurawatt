"""INT8 quantization workflow for ONNX NILM models using QDQ format."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process


class _ArrayCalibrationReader(CalibrationDataReader):
    """Feeds normalized calibration windows into ONNX Runtime static quantization."""

    def __init__(self, input_name: str, samples: np.ndarray) -> None:
        self._input_name = input_name
        self._samples = samples.astype(np.float32)
        self._idx = 0

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        if self._idx >= len(self._samples):
            return None
        item = {self._input_name: self._samples[self._idx : self._idx + 1]}
        self._idx += 1
        return item


def quantize_onnx_int8(
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    calibration_samples: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Quantize an FP32 ONNX model to INT8 using QDQ static quantization."""
    if not fp32_onnx_path.exists():
        raise FileNotFoundError(f"FP32 ONNX model not found at '{fp32_onnx_path}'.")

    int8_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    prep_path = int8_onnx_path.with_name(f"{int8_onnx_path.stem}_prep.onnx")

    quant_pre_process(str(fp32_onnx_path), str(prep_path))

    model = onnx.load(str(prep_path))
    input_tensor = model.graph.input[0]
    input_name = input_tensor.name
    dims = [d.dim_value if d.dim_value > 0 else 1 for d in input_tensor.type.tensor_type.shape.dim]

    if calibration_samples is not None and len(calibration_samples) > 0:
        cal_data = calibration_samples[: min(64, len(calibration_samples))]
    else:
        rng = np.random.default_rng(42)
        cal_data = rng.uniform(0.0, 1.0, size=(16, *dims[1:])).astype(np.float32)

    reader = _ArrayCalibrationReader(input_name, cal_data)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_onnx_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )

    if prep_path.exists():
        prep_path.unlink()

    q_model = onnx.load(str(int8_onnx_path))
    onnx.checker.check_model(q_model)

    fp32_bytes = fp32_onnx_path.stat().st_size
    int8_bytes = int8_onnx_path.stat().st_size
    reduction_pct = (1.0 - (int8_bytes / max(1, fp32_bytes))) * 100.0

    return {
        "fp32_path": str(fp32_onnx_path),
        "int8_path": str(int8_onnx_path),
        "fp32_size_kb": round(fp32_bytes / 1024.0, 2),
        "int8_size_kb": round(int8_bytes / 1024.0, 2),
        "size_reduction_percent": round(reduction_pct, 2),
        "quantization_type": "static_qdq_int8",
    }
