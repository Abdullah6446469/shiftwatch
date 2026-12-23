"""Synthetic dataset-shift generators used to benchmark detectors."""

from __future__ import annotations

import numpy as np


def mean_shift(
    x: np.ndarray, magnitude: float, std: np.ndarray, features: np.ndarray
) -> np.ndarray:
    """Shift selected features by ``magnitude`` reference standard deviations."""
    out = np.array(x, dtype=float, copy=True)
    out[:, features] += magnitude * std[features]
    return out


def gaussian_noise(
    x: np.ndarray, magnitude: float, std: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Add zero-mean Gaussian noise with sd = ``magnitude`` * per-feature reference sd."""
    return np.asarray(x, dtype=float) + rng.normal(0.0, 1.0, size=x.shape) * magnitude * std


def label_shift(
    x: np.ndarray,
    y: np.ndarray,
    positive_rate: float,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resample ``n`` rows so that the share of class 1 equals ``positive_rate``."""
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_pos = int(round(n * positive_rate))
    idx = np.r_[rng.choice(pos, n_pos, replace=True), rng.choice(neg, n - n_pos, replace=True)]
    return x[rng.permutation(idx)]
