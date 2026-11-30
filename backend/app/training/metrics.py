"""Physical-scale NILM evaluation metrics and non-AI baseline comparator."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def compute_regression_and_state_metrics(
    y_true_watts: np.ndarray,
    y_pred_watts: np.ndarray,
    appliance_names: List[str],
    on_threshold_watts: float = 15.0,
) -> Dict[str, object]:
    """Compute physical-scale NILM metrics.

    Expects y_true_watts and y_pred_watts of shape [N, A, W] or [N, A].
    """
    yt = np.asarray(y_true_watts, dtype=np.float64)
    yp = np.clip(np.asarray(y_pred_watts, dtype=np.float64), 0.0, None)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}.")

    err = yp - yt
    overall_mae = float(np.mean(np.abs(err)))
    overall_mse = float(np.mean(err ** 2))
    overall_rmse = float(np.sqrt(overall_mse))

    per_appliance: Dict[str, Dict[str, float]] = {}
    for idx, app in enumerate(appliance_names):
        a_true = yt[:, idx, ...]
        a_pred = yp[:, idx, ...]
        a_err = a_pred - a_true
        mae = float(np.mean(np.abs(a_err)))
        mse = float(np.mean(a_err ** 2))
        rmse = float(np.sqrt(mse))

        true_sum = float(np.sum(a_true))
        pred_sum = float(np.sum(a_pred))
        energy_err_pct = float(abs(pred_sum - true_sum) / max(true_sum, 1e-6) * 100.0)

        # ON/OFF state metrics
        t_on = a_true >= on_threshold_watts
        p_on = a_pred >= on_threshold_watts
        tp = int(np.sum(t_on & p_on))
        fp = int(np.sum((~t_on) & p_on))
        fn = int(np.sum(t_on & (~p_on)))
        tn = int(np.sum((~t_on) & (~p_on)))
        total = max(1, tp + fp + fn + tn)
        acc = (tp + tn) / total
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec) / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0

        per_appliance[app] = {
            "mae_watts": round(mae, 4),
            "mse_watts2": round(mse, 4),
            "rmse_watts": round(rmse, 4),
            "energy_error_percent": round(energy_err_pct, 2),
            "state_accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
        }

    return {
        "overall": {
            "mae_watts": round(overall_mae, 4),
            "mse_watts2": round(overall_mse, 4),
            "rmse_watts": round(overall_rmse, 4),
        },
        "per_appliance": per_appliance,
    }


class SimpleRuleBaseline:
    """Non-AI proportional/mean baseline for honest NILM model comparison.

    Explicitly NOT an AI model: predicts each appliance as a fixed share of aggregate
    learned from training-set mean ratios.
    """

    def __init__(self) -> None:
        self.shares: np.ndarray | None = None

    def fit(self, X_train_watts: np.ndarray, Y_train_watts: np.ndarray) -> "SimpleRuleBaseline":
        agg_mean = float(np.mean(X_train_watts)) + 1e-6
        axes = (0, 2) if Y_train_watts.ndim == 3 else (0,)
        app_means = np.mean(Y_train_watts, axis=axes)
        self.shares = np.clip(app_means / agg_mean, 0.0, 1.0)
        return self

    def predict(self, X_watts: np.ndarray, target_ndim: int = 3) -> np.ndarray:
        if self.shares is None:
            raise RuntimeError("SimpleRuleBaseline must be fitted before predict.")
        if target_ndim == 3:
            # X_watts: [N, 1, W], shares: [A] -> [N, A, W]
            return X_watts * self.shares.reshape(1, -1, 1)
        agg_mean_win = np.mean(X_watts, axis=-1)  # [N, 1]
        return agg_mean_win * self.shares.reshape(1, -1)
