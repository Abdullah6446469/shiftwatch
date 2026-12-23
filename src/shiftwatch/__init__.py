"""shiftwatch: dataset-shift detection and label-free accuracy estimation."""

from .detectors import (
    DetectionResult,
    DriftMonitor,
    classifier_two_sample_test,
    ks_detector,
    mmd_detector,
    psi,
    psi_detector,
)
from .estimation import atc_estimate, atc_threshold, average_confidence

__version__ = "0.1.0"

__all__ = [
    "DetectionResult",
    "DriftMonitor",
    "atc_estimate",
    "atc_threshold",
    "average_confidence",
    "classifier_two_sample_test",
    "ks_detector",
    "mmd_detector",
    "psi",
    "psi_detector",
]
