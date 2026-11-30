"""Model evaluation on physical-scale Watts and diagnostic plot generation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from app.data.preprocessing.normalization import NILMNormalizer
from app.training.metrics import SimpleRuleBaseline, compute_regression_and_state_metrics


def evaluate_nilm_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    normalizer: NILMNormalizer,
    appliance_names: List[str],
    train_loader: Optional[DataLoader] = None,
    report_dir: Optional[Path] = None,
    model_id: str = "model",
    train_losses: Optional[List[float]] = None,
    val_losses: Optional[List[float]] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Evaluate a trained NILM model on physical Watts scale and compare with heuristic baseline."""
    model.eval()
    dev = torch.device(device)
    model.to(dev)

    x_norm_list: List[np.ndarray] = []
    y_norm_list: List[np.ndarray] = []
    y_pred_norm_list: List[np.ndarray] = []

    with torch.no_grad():
        for x_b, y_b in test_loader:
            preds = model(x_b.to(dev)).cpu().numpy()
            x_norm_list.append(x_b.numpy())
            y_norm_list.append(y_b.numpy())
            y_pred_norm_list.append(preds)

    if not y_norm_list:
        raise ValueError("Test DataLoader is empty; cannot evaluate.")

    x_norm = np.concatenate(x_norm_list, axis=0)
    y_norm = np.concatenate(y_norm_list, axis=0)
    y_pred_norm = np.concatenate(y_pred_norm_list, axis=0)

    # Convert back to physical Watts
    y_true_watts = normalizer.inverse_transform_y(y_norm)
    y_pred_watts = normalizer.inverse_transform_y(y_pred_norm)

    # Reconstruct physical aggregate X for baseline & plotting
    if normalizer.method == "minmax":
        x_min = normalizer.x_params["min"]
        x_max = normalizer.x_params["max"]
        x_watts = x_norm * max(1e-6, x_max - x_min) + x_min
    else:
        x_mean = normalizer.x_params["mean"]
        x_std = normalizer.x_params["std"]
        x_watts = x_norm * max(1e-6, x_std) + x_mean
    x_watts = np.clip(x_watts, 0.0, None)

    ai_metrics = compute_regression_and_state_metrics(y_true_watts, y_pred_watts, appliance_names)

    # Non-AI Baseline comparison
    baseline_comparison: Dict[str, Any] = {"baseline_name": "SimpleRuleBaseline (non-AI proportional mean)", "evaluated": False}
    if train_loader is not None and len(train_loader) > 0:
        tx_list, ty_list = [], []
        for tx, ty in train_loader:
            tx_list.append(tx.numpy())
            ty_list.append(ty.numpy())
        tx_norm = np.concatenate(tx_list, axis=0)
        ty_norm = np.concatenate(ty_list, axis=0)
        ty_watts = normalizer.inverse_transform_y(ty_norm)
        if normalizer.method == "minmax":
            tx_watts = tx_norm * max(1e-6, normalizer.x_params["max"] - normalizer.x_params["min"]) + normalizer.x_params["min"]
        else:
            tx_watts = tx_norm * max(1e-6, normalizer.x_params["std"]) + normalizer.x_params["mean"]
        baseline = SimpleRuleBaseline().fit(np.clip(tx_watts, 0.0, None), ty_watts)
        b_pred_watts = baseline.predict(x_watts, target_ndim=y_true_watts.ndim)
        b_metrics = compute_regression_and_state_metrics(y_true_watts, b_pred_watts, appliance_names)
        baseline_comparison = {
            "baseline_name": "SimpleRuleBaseline (non-AI proportional mean)",
            "evaluated": True,
            "overall": b_metrics["overall"],
            "per_appliance": b_metrics["per_appliance"],
        }

    plot_paths: Dict[str, str] = {}
    if report_dir is not None:
        out_dir = report_dir / model_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Loss curves
        if train_losses and val_losses:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(range(1, len(train_losses) + 1), train_losses, label="Train MSE")
            ax.plot(range(1, len(val_losses) + 1), val_losses, label="Validation MSE")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Normalized MSE Loss")
            ax.set_title(f"Training & Validation Loss ({model_id})")
            ax.legend()
            loss_path = out_dir / "loss_curve.png"
            fig.tight_layout()
            fig.savefig(loss_path, dpi=120)
            plt.close(fig)
            plot_paths["loss_curve"] = str(loss_path)

        # 2. Actual vs predicted for first test window (seq2seq)
        if y_true_watts.ndim == 3 and len(y_true_watts) > 0:
            n_apps = len(appliance_names)
            fig, axes = plt.subplots(n_apps, 1, figsize=(9, max(3, 2.2 * n_apps)), sharex=True)
            if n_apps == 1:
                axes = [axes]
            for i, app in enumerate(appliance_names):
                axes[i].plot(y_true_watts[0, i], label="Actual (W)")
                axes[i].plot(y_pred_watts[0, i], label="Predicted (W)", linestyle="--")
                axes[i].set_ylabel("Watts")
                axes[i].set_title(app)
                axes[i].legend(loc="upper right", fontsize=8)
            axes[-1].set_xlabel("Window Sample Index")
            avp_path = out_dir / "actual_vs_predicted.png"
            fig.tight_layout()
            fig.savefig(avp_path, dpi=120)
            plt.close(fig)
            plot_paths["actual_vs_predicted"] = str(avp_path)

            # 3. Aggregate vs Sum of Disaggregated Predictions
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(x_watts[0, 0], label="Aggregate Input (W)", color="black")
            ax.plot(np.sum(y_pred_watts[0], axis=0), label="Sum of Predicted Appliances (W)", linestyle="--")
            ax.set_xlabel("Window Sample Index")
            ax.set_ylabel("Watts")
            ax.set_title("Aggregate vs Disaggregated Power")
            ax.legend()
            agg_path = out_dir / "aggregate_vs_disaggregated.png"
            fig.tight_layout()
            fig.savefig(agg_path, dpi=120)
            plt.close(fig)
            plot_paths["aggregate_vs_disaggregated"] = str(agg_path)

        report_json_path = out_dir / "evaluation_report.json"
        report_payload = {
            "model_id": model_id,
            "metrics": ai_metrics,
            "baseline_comparison": baseline_comparison,
            "plots": plot_paths,
        }
        report_json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        plot_paths["report_json"] = str(report_json_path)

    return {
        "metrics": ai_metrics,
        "baseline_comparison": baseline_comparison,
        "plots": plot_paths,
    }
