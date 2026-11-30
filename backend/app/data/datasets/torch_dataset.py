"""PyTorch Dataset implementation for NEURAWATT NILM windows."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class NILMDataset(Dataset):
    """PyTorch Dataset returning (X, Y) tensors compatible with Conv1d.

    Tensor shapes per item:
    - X: [1, window_length]
    - Y: [n_appliances, window_length] (seq2seq) or [n_appliances] (seq2point)
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        appliance_names: Optional[List[str]] = None,
        selected_appliances: Optional[Sequence[str]] = None,
    ) -> None:
        if len(X) != len(Y):
            raise ValueError(f"Mismatched X ({len(X)}) and Y ({len(Y)}) sample counts.")

        self.appliance_names = list(appliance_names) if appliance_names else []
        if selected_appliances and self.appliance_names:
            indices = [self.appliance_names.index(a) for a in selected_appliances if a in self.appliance_names]
            if not indices:
                raise ValueError(f"None of {selected_appliances} found in {self.appliance_names}.")
            Y = Y[:, indices, :] if Y.ndim == 3 else Y[:, indices]
            self.appliance_names = [self.appliance_names[i] for i in indices]

        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.Y = torch.as_tensor(Y, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.Y[idx]

    @classmethod
    def from_npz(
        cls,
        npz_path: Path,
        selected_appliances: Optional[Sequence[str]] = None,
    ) -> "NILMDataset":
        data = np.load(npz_path, allow_pickle=True)
        X = data["X"]
        Y = data["Y"]
        apps = data["appliances"].tolist() if "appliances" in data else None
        return cls(X=X, Y=Y, appliance_names=apps, selected_appliances=selected_appliances)

    @classmethod
    def from_parquet(
        cls,
        parquet_path: Path,
        window_length: int,
        appliance_columns: Optional[List[str]] = None,
    ) -> "NILMDataset":
        df = pd.read_parquet(parquet_path)
        x_cols = [f"x_{i}" for i in range(window_length)]
        X = df[x_cols].to_numpy(dtype=np.float32)[:, np.newaxis, :]
        apps = appliance_columns or sorted(
            {c.rsplit("_", 1)[0] for c in df.columns if c.startswith("y_") is False and "_" in c and not c.startswith("x_")}
        )
        y_list = []
        for app in apps:
            cols = [f"y_{app}_{i}" for i in range(window_length)]
            y_list.append(df[cols].to_numpy(dtype=np.float32))
        Y = np.stack(y_list, axis=1)
        return cls(X=X, Y=Y, appliance_names=apps)
