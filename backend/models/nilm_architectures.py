"""PyTorch 1D-CNN regression & Denoising Autoencoder definitions for NEURAWATT NILM.

These architectures match the NEURAWATT technical plan:
- Secondary architecture: Denoising Autoencoder for noise filtering & signal reconstruction.
- Primary model: 1D-CNN regression for multi-appliance power disaggregation.
- Edge optimization: ONNX FP32 export and dynamic INT8 quantization for ARM/NPU gateways.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

try:
    import onnxruntime as ort  # noqa: F401

    ONNXRUNTIME_AVAILABLE = True
except ImportError:
    ONNXRUNTIME_AVAILABLE = False


if TORCH_AVAILABLE:

    class DenoisingAutoencoder1D(nn.Module):
        """1D Convolutional Autoencoder for aggregate power noise filtering."""

        def __init__(self, window_size: int = 59) -> None:
            super().__init__()
            self.window_size = window_size
            self.encoder = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv1d(16, 8, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
            )
            self.decoder = nn.Sequential(
                nn.Conv1d(8, 16, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv1d(16, 1, kernel_size=5, padding=2),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            z = self.encoder(x)
            return self.decoder(z)

    class CNN1DDisaggregator(nn.Module):
        """1D-CNN sequence-to-point regression model for appliance disaggregation."""

        def __init__(self, window_size: int = 59, num_appliances: int = 8) -> None:
            super().__init__()
            self.window_size = window_size
            self.num_appliances = num_appliances
            self.features = nn.Sequential(
                nn.Conv1d(1, 30, kernel_size=7, padding=3),
                nn.ReLU(inplace=True),
                nn.Conv1d(30, 40, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv1d(40, 50, kernel_size=5, padding=2),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool1d(1),
            )
            self.regressor = nn.Sequential(
                nn.Flatten(),
                nn.Linear(50, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, num_appliances),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            h = self.features(x)
            return self.regressor(h)

    def export_to_onnx_and_quantize(
        model: "nn.Module",
        window_size: int,
        fp32_path: Path,
        int8_path: Path,
    ) -> Tuple[Path, Path]:
        """Export a trained PyTorch model to ONNX FP32 and quantize to INT8."""
        model.eval()
        dummy = torch.randn(1, 1, window_size, dtype=torch.float32)
        fp32_path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            model,
            dummy,
            str(fp32_path),
            input_names=["aggregate_window"],
            output_names=["appliance_powers"],
            dynamic_axes={"aggregate_window": {0: "batch"}, "appliance_powers": {0: "batch"}},
            opset_version=17,
        )
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
        return fp32_path, int8_path


def get_runtime_capabilities() -> Dict[str, Any]:
    """Report which ML/edge runtimes are installed in the current environment."""
    return {
        "torch_available": TORCH_AVAILABLE,
        "onnxruntime_available": ONNXRUNTIME_AVAILABLE,
        "primary_model": "1D-CNN Regression (PyTorch)",
        "secondary_model": "1D Denoising Autoencoder",
        "export_format": "ONNX (opset 17)",
        "quantization": "FP32 -> INT8 (Dynamic)",
        "target_hardware": "ARM / NPU Edge Gateway",
    }
