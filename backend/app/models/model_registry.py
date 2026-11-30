"""Model factory and artifact loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from app.models.autoencoder import AutoencoderEnhancedCNN1D
from app.models.cnn1d import NILMCNN1D


def build_nilm_model(config: Dict[str, Any]) -> nn.Module:
    """Instantiate a NILM PyTorch model from configuration dictionary."""
    arch = str(config.get("architecture", "cnn1d")).lower()
    num_appliances = int(config["num_appliances"])
    window_length = int(config.get("window_length", 99))
    dropout = float(config.get("dropout", 0.1))
    mode = str(config.get("mode", "seq2seq"))

    if arch == "autoencoder_cnn1d":
        return AutoencoderEnhancedCNN1D(
            num_appliances=num_appliances,
            window_length=window_length,
            dropout=dropout,
            mode=mode,
        )

    channels = config.get("channels", (32, 64, 64, 32))
    kernel_sizes = config.get("kernel_sizes", (7, 5, 5, 3))
    return NILMCNN1D(
        num_appliances=num_appliances,
        in_channels=int(config.get("in_channels", 1)),
        window_length=window_length,
        channels=channels,
        kernel_sizes=kernel_sizes,
        dropout=dropout,
        mode=mode,
    )


def load_model_from_checkpoint(checkpoint_path: Path, device: str = "cpu") -> Tuple[nn.Module, Dict[str, Any]]:
    """Load a trained NILM model and its metadata from a .pt checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at '{checkpoint_path}'.")
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = payload["model_config"]
    model = build_nilm_model(config)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload
