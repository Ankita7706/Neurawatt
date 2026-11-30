"""Leakage-safe normalization and inverse transformation for NILM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class NILMNormalizer:
    """Normalizes aggregate input X and appliance targets Y using training-set statistics only."""

    def __init__(self, method: str = "minmax", eps: float = 1e-6) -> None:
        method_l = method.lower().strip()
        if method_l not in {"minmax", "zscore"}:
            raise ValueError(f"Unsupported normalization method '{method}'. Use 'minmax' or 'zscore'.")
        self.method = method_l
        self.eps = eps
        self.x_params: Dict[str, float] = {}
        self.y_params: Dict[str, List[float]] = {}
        self.fitted: bool = False

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray) -> "NILMNormalizer":
        """Fit normalization parameters exclusively on training arrays."""
        x_flat = X_train.astype(np.float64)
        # Y can be [N, A, W] or [N, A]
        y_axes = (0, 2) if Y_train.ndim == 3 else (0,)
        y_f = Y_train.astype(np.float64)

        if self.method == "minmax":
            self.x_params = {"min": float(np.min(x_flat)), "max": float(np.max(x_flat))}
            self.y_params = {
                "min": np.min(y_f, axis=y_axes).tolist(),
                "max": np.max(y_f, axis=y_axes).tolist(),
            }
        else:
            self.x_params = {"mean": float(np.mean(x_flat)), "std": float(np.std(x_flat))}
            self.y_params = {
                "mean": np.mean(y_f, axis=y_axes).tolist(),
                "std": np.std(y_f, axis=y_axes).tolist(),
            }
        self.fitted = True
        return self

    def transform_x(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("NILMNormalizer must be fitted before transform_x.")
        x = X.astype(np.float32)
        if self.method == "minmax":
            denom = max(self.eps, self.x_params["max"] - self.x_params["min"])
            return ((x - self.x_params["min"]) / denom).astype(np.float32)
        denom = max(self.eps, self.x_params["std"])
        return ((x - self.x_params["mean"]) / denom).astype(np.float32)

    def transform_y(self, Y: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("NILMNormalizer must be fitted before transform_y.")
        y = Y.astype(np.float32)
        shape = (1, -1, 1) if y.ndim == 3 else (1, -1)
        if self.method == "minmax":
            y_min = np.asarray(self.y_params["min"], dtype=np.float32).reshape(shape)
            y_max = np.asarray(self.y_params["max"], dtype=np.float32).reshape(shape)
            denom = np.maximum(self.eps, y_max - y_min)
            return ((y - y_min) / denom).astype(np.float32)
        y_mean = np.asarray(self.y_params["mean"], dtype=np.float32).reshape(shape)
        y_std = np.maximum(self.eps, np.asarray(self.y_params["std"], dtype=np.float32).reshape(shape))
        return ((y - y_mean) / y_std).astype(np.float32)

    def inverse_transform_y(self, Y_norm: np.ndarray) -> np.ndarray:
        """Recover physical power values in Watts from normalized model predictions."""
        if not self.fitted:
            raise RuntimeError("NILMNormalizer must be fitted before inverse_transform_y.")
        y = Y_norm.astype(np.float32)
        shape = (1, -1, 1) if y.ndim == 3 else (1, -1)
        if self.method == "minmax":
            y_min = np.asarray(self.y_params["min"], dtype=np.float32).reshape(shape)
            y_max = np.asarray(self.y_params["max"], dtype=np.float32).reshape(shape)
            denom = np.maximum(self.eps, y_max - y_min)
            watts = y * denom + y_min
        else:
            y_mean = np.asarray(self.y_params["mean"], dtype=np.float32).reshape(shape)
            y_std = np.maximum(self.eps, np.asarray(self.y_params["std"], dtype=np.float32).reshape(shape))
            watts = y * y_std + y_mean
        return np.clip(watts, 0.0, None).astype(np.float32)

    def save(self, path: Path) -> None:
        payload = {
            "method": self.method,
            "eps": self.eps,
            "x_params": self.x_params,
            "y_params": self.y_params,
            "fitted": self.fitted,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "NILMNormalizer":
        payload = json.loads(path.read_text(encoding="utf-8"))
        inst = cls(method=payload["method"], eps=payload.get("eps", 1e-6))
        inst.x_params = payload["x_params"]
        inst.y_params = payload["y_params"]
        inst.fitted = bool(payload["fitted"])
        return inst
