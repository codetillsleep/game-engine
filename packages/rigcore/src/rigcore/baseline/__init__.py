"""Classical baseline auto-rigging: landmark-fitted template joints and skin weights (P3-03)."""

from rigcore.baseline.joints import (
    REQUIRED_LANDMARK_IDS,
    fit_template_joints_from_landmarks,
)
from rigcore.baseline.weights import compute_classical_skin_weights

__all__ = [
    "REQUIRED_LANDMARK_IDS",
    "compute_classical_skin_weights",
    "fit_template_joints_from_landmarks",
]
