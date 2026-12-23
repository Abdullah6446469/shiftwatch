"""Label-free accuracy estimation under distribution shift.

``atc_*`` implements Average Thresholded Confidence from
Garg et al., "Leveraging Unlabeled Data to Predict Out-of-Distribution Performance"
(ICLR 2022). ``average_confidence`` is the standard mean max-softmax baseline.
"""

from __future__ import annotations

import numpy as np


def _max_prob(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2:
        raise ValueError("probs must be 2-D (n_samples, n_classes)")
    return p.max(axis=1)


def average_confidence(probs: np.ndarray) -> float:
    """Estimated accuracy = mean of the model's max predicted probability."""
    return float(_max_prob(probs).mean())


def atc_threshold(val_probs: np.ndarray, val_labels: np.ndarray) -> float:
    """Pick t so that the fraction of validation scores above t equals validation accuracy."""
    probs = np.asarray(val_probs)
    acc = float(np.mean(probs.argmax(1) == np.asarray(val_labels)))
    return float(np.quantile(_max_prob(probs), 1.0 - acc))


def atc_estimate(target_probs: np.ndarray, threshold: float) -> float:
    """Estimated accuracy = fraction of target samples with confidence above ``threshold``."""
    return float(np.mean(_max_prob(target_probs) > threshold))
