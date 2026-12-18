# Author: David Li, SISHK

"""Sensor adapters: altitude/motion inputs that are not camera frames."""

from .motion import (
    TinyHarOnnx,
    UnavailableMotionClassifier,
    create_motion_classifier,
)

__all__ = [
    "TinyHarOnnx",
    "UnavailableMotionClassifier",
    "create_motion_classifier",
]
