"""Optional 1D-CNN Denoising Autoencoder module for aggregate NILM signals."""

from __future__ import annotations

import torch
import torch.nn as nn

from app.models.cnn1d import NILMCNN1D


class NILMDenoisingAutoencoder(nn.Module):
    """1D Convolutional Autoencoder for aggregate noise filtering & reconstruction."""

    def __init__(self, in_channels: int = 1, latent_channels: int = 16) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.latent_channels = latent_channels

        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, latent_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv1d(latent_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, in_channels, kernel_size=5, padding=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


class AutoencoderEnhancedCNN1D(nn.Module):
    """Combines a denoising Autoencoder frontend with the 1D-CNN disaggregator."""

    def __init__(
        self,
        num_appliances: int,
        window_length: int = 99,
        dropout: float = 0.1,
        mode: str = "seq2seq",
    ) -> None:
        super().__init__()
        self.autoencoder = NILMDenoisingAutoencoder(in_channels=1, latent_channels=16)
        # Feed both raw aggregate and denoised reconstruction (2 channels) into CNN1D
        self.cnn = NILMCNN1D(
            num_appliances=num_appliances,
            in_channels=2,
            window_length=window_length,
            dropout=dropout,
            mode=mode,
        )
        self.num_appliances = num_appliances
        self.window_length = window_length
        self.dropout_rate = dropout
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        denoised = self.autoencoder(x)
        combined = torch.cat([x, denoised], dim=1)
        return self.cnn(combined)

    def get_config(self) -> dict:
        return {
            "architecture": "autoencoder_cnn1d",
            "num_appliances": self.num_appliances,
            "in_channels": 1,
            "window_length": self.window_length,
            "channels": self.cnn.channels,
            "kernel_sizes": self.cnn.kernel_sizes,
            "dropout": self.dropout_rate,
            "mode": self.mode,
        }
