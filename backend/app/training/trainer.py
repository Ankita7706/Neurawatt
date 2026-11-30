"""PyTorch NILM training loop with early stopping and checkpointing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.core.logging import get_logger
from app.training.checkpointing import save_checkpoint
from app.utils.reproducibility import set_seed

logger = get_logger(__name__)


@dataclass
class TrainingResult:
    checkpoint_path: Path
    epochs_completed: int
    best_val_loss: float
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    val_maes_norm: List[float] = field(default_factory=list)


def train_nilm_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    appliance_names: List[str],
    checkpoint_path: Path,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    patience: int = 5,
    device: str = "cpu",
    seed: int = 42,
    progress_callback: Optional[Callable[[float], None]] = None,
    extra_metadata: Optional[Dict[str, object]] = None,
) -> TrainingResult:
    """Train a 1D-CNN or Autoencoder-CNN model using MSE loss and Adam optimizer."""
    set_seed(seed)
    dev = torch.device(device)
    model = model.to(dev)

    criterion = nn.MSELoss()
    mae_fn = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_losses: List[float] = []
    val_losses: List[float] = []
    val_maes: List[float] = []

    best_val_loss = float("inf")
    epochs_without_improve = 0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(dev)
            y_batch = y_batch.to(dev)
            optimizer.zero_grad()
            preds = model(x_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        epoch_train_loss = running_loss / max(1, n_batches)
        train_losses.append(round(epoch_train_loss, 6))

        # Validation pass
        if val_loader is not None and len(val_loader) > 0:
            model.eval()
            val_loss_sum = 0.0
            val_mae_sum = 0.0
            val_batches = 0
            with torch.no_grad():
                for x_val, y_val in val_loader:
                    x_val = x_val.to(dev)
                    y_val = y_val.to(dev)
                    v_preds = model(x_val)
                    val_loss_sum += float(criterion(v_preds, y_val).item())
                    val_mae_sum += float(mae_fn(v_preds, y_val).item())
                    val_batches += 1
            epoch_val_loss = val_loss_sum / max(1, val_batches)
            epoch_val_mae = val_mae_sum / max(1, val_batches)
        else:
            epoch_val_loss = epoch_train_loss
            epoch_val_mae = 0.0

        val_losses.append(round(epoch_val_loss, 6))
        val_maes.append(round(epoch_val_mae, 6))

        if epoch_val_loss < best_val_loss - 1e-6:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            epochs_without_improve = 0
            cfg = model.get_config() if hasattr(model, "get_config") else {}
            save_checkpoint(
                path=checkpoint_path,
                model=model,
                model_config=cfg,
                appliance_names=appliance_names,
                epoch=epoch,
                val_loss=best_val_loss,
                extra_metadata=extra_metadata,
            )
        else:
            epochs_without_improve += 1

        if progress_callback:
            progress_callback(min(95.0, 10.0 + (epoch / max(1, epochs)) * 85.0))

        logger.info(
            "epoch=%d/%d train_loss=%.6f val_loss=%.6f best_epoch=%d",
            epoch,
            epochs,
            epoch_train_loss,
            epoch_val_loss,
            best_epoch,
        )

        if epochs_without_improve >= patience:
            logger.info("Early stopping triggered at epoch %d.", epoch)
            break

    return TrainingResult(
        checkpoint_path=checkpoint_path,
        epochs_completed=len(train_losses),
        best_val_loss=round(best_val_loss, 6),
        train_losses=train_losses,
        val_losses=val_losses,
        val_maes_norm=val_maes,
    )
