"""1D-CNN regression model for multi-appliance NILM disaggregation."""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn


class NILMCNN1D(nn.Module):
    """Configurable 1D-CNN for sequence-to-sequence or sequence-to-point power estimation.

    Input shape:  [batch_size, in_channels, window_length]
    Output shape: [batch_size, num_appliances, window_length] (seq2seq)
                  or [batch_size, num_appliances] (seq2point)
    """

    def __init__(
        self,
        num_appliances: int,
        in_channels: int = 1,
        window_length: int = 99,
        channels: Sequence[int] = (32, 64, 64, 32),
        kernel_sizes: Sequence[int] = (7, 5, 5, 3),
        dropout: float = 0.1,
        mode: str = "seq2seq",
    ) -> None:
        super().__init__()
        if len(channels) != len(kernel_sizes):
            raise ValueError("channels and kernel_sizes must have the same length.")
        if mode not in {"seq2seq", "seq2point"}:
            raise ValueError(f"Unsupported mode '{mode}'. Use 'seq2seq' or 'seq2point'.")

        self.num_appliances = num_appliances
        self.in_channels = in_channels
        self.window_length = window_length
        self.channels = list(channels)
        self.kernel_sizes = list(kernel_sizes)
        self.dropout_rate = dropout
        self.mode = mode

        layers: List[nn.Module] = []
        prev_c = in_channels
        for out_c, k in zip(self.channels, self.kernel_sizes):
            pad = k // 2
            layers.append(nn.Conv1d(prev_c, out_c, kernel_size=k, padding=pad))
            layers.append(nn.BatchNorm1d(out_c))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
            prev_c = out_c

        self.backbone = nn.Sequential(*layers)

        if mode == "seq2seq":
            self.head = nn.Conv1d(prev_c, num_appliances, kernel_size=1)
        else:
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(prev_c, num_appliances),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)

    def get_config(self) -> dict:
        return {
            "architecture": "cnn1d",
            "num_appliances": self.num_appliances,
            "in_channels": self.in_channels,
            "window_length": self.window_length,
            "channels": self.channels,
            "kernel_sizes": self.kernel_sizes,
            "dropout": self.dropout_rate,
            "mode": self.mode,
        }
