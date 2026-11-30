"""Training-only data augmentation for NILM windows."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def augment_training_windows(
    X: np.ndarray,
    Y: np.ndarray,
    noise_std_watts: float = 5.0,
    scale_range: Tuple[float, float] = (0.92, 1.08),
    max_shift_samples: int = 2,
    dropout_prob: float = 0.02,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply physically plausible augmentations to training windows only."""
    if len(X) == 0:
        return X, Y

    rng = np.random.default_rng(seed)
    X_aug = X.copy().astype(np.float32)
    Y_aug = Y.copy().astype(np.float32)

    # 1. Bounded power scaling (applied consistently to X and Y)
    scales = rng.uniform(scale_range[0], scale_range[1], size=(len(X_aug), 1, 1)).astype(np.float32)
    X_aug *= scales
    if Y_aug.ndim == 3:
        Y_aug *= scales
    else:
        Y_aug *= scales[:, :, 0]

    # 2. Small circular time shifts
    if max_shift_samples > 0 and Y_aug.ndim == 3:
        for i in range(len(X_aug)):
            shift = int(rng.integers(-max_shift_samples, max_shift_samples + 1))
            if shift != 0:
                X_aug[i] = np.roll(X_aug[i], shift, axis=-1)
                Y_aug[i] = np.roll(Y_aug[i], shift, axis=-1)

    # 3. Gaussian measurement noise on aggregate input only
    if noise_std_watts > 0:
        X_aug = np.clip(X_aug + rng.normal(0.0, noise_std_watts, size=X_aug.shape).astype(np.float32), 0.0, None)

    # 4. Random sensor dropout masking on aggregate input
    if dropout_prob > 0:
        mask = rng.random(X_aug.shape) < dropout_prob
        X_aug[mask] = 0.0

    return X_aug, Y_aug
