# Author: David Li, SISHK

"""Traffic-light state from the pedestrian classifier.

The model is a 3-class MobileNetV2 (red, green, unknown) trained for pedestrian
signals. A wrong "green" is dangerous, so low confidence and an unstable reading
become ``unknown`` and the app never tells the user it is safe to cross.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import exp


class LightState(str, Enum):
    RED = "red"
    GREEN = "green"
    YELLOW = "yellow"
    UNKNOWN = "unknown"

    @property
    def speech(self) -> str:
        return {
            LightState.RED: "red",
            LightState.GREEN: "green",
            LightState.YELLOW: "yellow",
            LightState.UNKNOWN: "unknown",
        }[self]


@dataclass(frozen=True)
class TrafficLightReading:
    state: LightState
    confidence: float = 0.0
    label: str = ""
    detail: str = ""


def _softmax(values: list[float]) -> list[float]:
    if not values:
        return []
    top = max(values)
    exps = [exp(value - top) for value in values]
    total = sum(exps) or 1.0
    return [value / total for value in exps]


def classify_logits(values, labels: list[str]) -> TrafficLightReading:
    """Map raw classifier logits (or probabilities) to a pedestrian state."""
    scores = [float(value) for value in values]
    if not scores or not labels:
        return TrafficLightReading(LightState.UNKNOWN, 0.0, "empty")
    total = sum(scores)
    if all(0.0 <= value <= 1.0 for value in scores) and abs(total - 1.0) < 0.05:
        # The Autoware export already applies softmax; do not flatten it again.
        probabilities = scores
    else:
        probabilities = _softmax(scores)
    index = max(range(len(probabilities)), key=probabilities.__getitem__)
    label = labels[index] if index < len(labels) else "unknown"
    confidence = probabilities[index]
    if confidence < 0.60:
        return TrafficLightReading(
            LightState.UNKNOWN, confidence, label, "low confidence"
        )
    stripped = label.strip().lower()
    if "red" in stripped and "green" not in stripped:
        state = LightState.RED
    elif "green" in stripped and "red" not in stripped:
        state = LightState.GREEN
    elif "yellow" in stripped or "amber" in stripped:
        state = LightState.YELLOW
    else:
        state = LightState.UNKNOWN
    return TrafficLightReading(state, confidence, label)
