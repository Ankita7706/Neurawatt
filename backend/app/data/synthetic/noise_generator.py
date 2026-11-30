"""Configurable measurement noise generator for synthetic NILM aggregate signals."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict

import numpy as np


class NoiseSeverity(str, Enum):
    CLEAN = "clean"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


@dataclass
class NoiseConfig:
    severity: NoiseSeverity = NoiseSeverity.LOW
    gaussian_std_watts: float = 8.0
    offset_watts: float = 2.0
    drift_amplitude_watts: float = 5.0
    spike_probability: float = 0.002
    spike_magnitude_watts: float = 60.0
    quantization_step_watts: float = 0.5
    low_freq_amplitude_watts: float = 4.0


NOISE_PRESETS: Dict[NoiseSeverity, NoiseConfig] = {
    NoiseSeverity.CLEAN: NoiseConfig(
        severity=NoiseSeverity.CLEAN,
        gaussian_std_watts=0.0,
        offset_watts=0.0,
        drift_amplitude_watts=0.0,
        spike_probability=0.0,
        spike_magnitude_watts=0.0,
        quantization_step_watts=0.0,
        low_freq_amplitude_watts=0.0,
    ),
    NoiseSeverity.LOW: NoiseConfig(
        severity=NoiseSeverity.LOW,
        gaussian_std_watts=6.0,
        offset_watts=1.5,
        drift_amplitude_watts=3.0,
        spike_probability=0.001,
        spike_magnitude_watts=35.0,
        quantization_step_watts=0.5,
        low_freq_amplitude_watts=2.5,
    ),
    NoiseSeverity.MODERATE: NoiseConfig(
        severity=NoiseSeverity.MODERATE,
        gaussian_std_watts=18.0,
        offset_watts=4.0,
        drift_amplitude_watts=10.0,
        spike_probability=0.003,
        spike_magnitude_watts=80.0,
        quantization_step_watts=1.0,
        low_freq_amplitude_watts=8.0,
    ),
    NoiseSeverity.HIGH: NoiseConfig(
        severity=NoiseSeverity.HIGH,
        gaussian_std_watts=40.0,
        offset_watts=8.0,
        drift_amplitude_watts=20.0,
        spike_probability=0.008,
        spike_magnitude_watts=150.0,
        quantization_step_watts=2.0,
        low_freq_amplitude_watts=15.0,
    ),
}


def generate_measurement_noise(
    n_samples: int,
    severity: NoiseSeverity | str = NoiseSeverity.LOW,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate realistic composite measurement noise (never negative-clipping ground truth)."""
    sev = NoiseSeverity(severity) if isinstance(severity, str) else severity
    cfg = NOISE_PRESETS[sev]
    if sev == NoiseSeverity.CLEAN:
        return np.zeros(n_samples, dtype=np.float64)

    gen = rng if rng is not None else np.random.default_rng(42)
    t = np.linspace(0.0, 2.0 * np.pi, n_samples)

    noise = gen.normal(0.0, cfg.gaussian_std_watts, size=n_samples)
    noise += cfg.offset_watts
    noise += cfg.drift_amplitude_watts * np.sin(t + gen.uniform(0, 2 * np.pi))
    noise += cfg.low_freq_amplitude_watts * np.sin(3.0 * t + gen.uniform(0, 2 * np.pi))

    if cfg.spike_probability > 0:
        spike_mask = gen.random(n_samples) < cfg.spike_probability
        spikes = gen.uniform(0.5 * cfg.spike_magnitude_watts, cfg.spike_magnitude_watts, size=n_samples)
        noise[spike_mask] += spikes[spike_mask]

    if cfg.quantization_step_watts > 0:
        noise = np.round(noise / cfg.quantization_step_watts) * cfg.quantization_step_watts

    return noise
