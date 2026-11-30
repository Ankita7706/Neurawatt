"""Model checkpoint saving and loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn


def save_checkpoint(
    path: Path,
    model: nn.Module,
    model_config: Dict[str, Any],
    appliance_names: list[str],
    epoch: int,
    val_loss: float,
    extra_metadata: Dict[str, Any] | None = None,
) -> None:
    """Persist PyTorch model weights and metadata to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": model_config,
        "appliance_names": appliance_names,
        "epoch": epoch,
        "val_loss": val_loss,
        "state_dict": model.state_dict(),
        "extra_metadata": extra_metadata or {},
    }
    torch.save(payload, path)
