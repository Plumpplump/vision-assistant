# Author: David Li, SISHK

"""Vertical motion from IMU + barometer windows.

A barometer alone cannot tell a lift from stairs from a pressure gust. This
module defines the small window/classifier contract used by the TinyHAR-style
1D CNN and provides a deterministic rule-based fallback so the feature works
before any weights exist.

Pure python: the ONNX adapter lives in ``adapters/sensors/motion.py``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

DEFAULT_RATE_HZ = 50
DEFAULT_WINDOW_S = 2.0
DEFAULT_HOP_S = 0.5


class VerticalMotion(str, Enum):
    UNKNOWN = "unknown"
    STILL = "still"
    WALK = "walk"
    STAIRS_UP = "stairs_up"
    STAIRS_DOWN = "stairs_down"
    LIFT = "lift"
    ESCALATOR = "escalator"

    @property
    def speech(self) -> str:
        return {
            VerticalMotion.UNKNOWN: "",
            VerticalMotion.STILL: "standing still",
            VerticalMotion.WALK: "walking",
            VerticalMotion.STAIRS_UP: "going upstairs",
            VerticalMotion.STAIRS_DOWN: "going downstairs",
            VerticalMotion.LIFT: "in a lift",
            VerticalMotion.ESCALATOR: "on an escalator",
        }[self]


@dataclass(frozen=True)
class MotionSample:
    """One IMU/barometer sample. Acceleration in m/s², altitude in metres."""

    ax: float = 0.0
    ay: float = 0.0
    az: float = 9.81
    gx: float = 0.0
    gy: float = 0.0
    gz: float = 0.0
    altitude_m: float | None = None
    timestamp: float = 0.0


@dataclass(frozen=True)
class MotionPrediction:
    motion: VerticalMotion
    confidence: float = 0.0
    source: str = "rule"


@dataclass(frozen=True)
class MotionWindow:
    samples: tuple[MotionSample, ...]

    @property
    def duration_s(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        first, last = self.samples[0], self.samples[-1]
        if last.timestamp > first.timestamp:
            return last.timestamp - first.timestamp
        return float(len(self.samples) - 1) / DEFAULT_RATE_HZ

    def magnitude_std(self) -> float:
        magnitudes = [
            math.sqrt(sample.ax**2 + sample.ay**2 + sample.az**2)
            for sample in self.samples
        ]
        if len(magnitudes) < 2:
            return 0.0
        mean = sum(magnitudes) / len(magnitudes)
        variance = sum((value - mean) ** 2 for value in magnitudes) / len(
            magnitudes
        )
        return math.sqrt(variance)

    def altitude_slope_mps(self) -> float | None:
        points = [
            (sample.timestamp, sample.altitude_m)
            for sample in self.samples
            if sample.altitude_m is not None
        ]
        if len(points) < 2:
            return None
        first_t, first_h = points[0]
        last_t, last_h = points[-1]
        if last_t <= first_t:
            return None
        return (last_h - first_h) / (last_t - first_t)

    def channels(self) -> list[list[float]]:
        """(C, T) channels for the ONNX model."""
        return [
            [sample.ax for sample in self.samples],
            [sample.ay for sample in self.samples],
            [sample.az for sample in self.samples],
            [sample.gx for sample in self.samples],
            [sample.gy for sample in self.samples],
            [sample.gz for sample in self.samples],
            [
                sample.altitude_m if sample.altitude_m is not None else 0.0
                for sample in self.samples
            ],
        ]


class MotionClassifier(Protocol):
    name: str

    def classify(self, window: MotionWindow) -> MotionPrediction: ...


class RuleBasedMotionClassifier:
    """Deterministic fallback; no weights, good enough to test the plumbing.

    Thresholds are deliberately conservative and tuned for a phone in a pocket
    or a chest-worn device. The model should replace this once it has real
    labelled data, not be trusted from a few synthetic samples.
    """

    name = "rule"

    def classify(self, window: MotionWindow) -> MotionPrediction:
        if len(window.samples) < 3:
            return MotionPrediction(VerticalMotion.UNKNOWN, 0.0, self.name)
        std = window.magnitude_std()
        slope = window.altitude_slope_mps()
        if slope is None:
            if std < 0.12:
                return MotionPrediction(VerticalMotion.STILL, 0.55, self.name)
            return MotionPrediction(VerticalMotion.WALK, 0.55, self.name)

        # Pressure falls as altitude rises; slope is metres/second here.
        rising = slope > 0.03
        falling = slope < -0.03
        if abs(slope) < 0.03 and std < 0.12:
            return MotionPrediction(VerticalMotion.STILL, 0.7, self.name)
        if abs(slope) >= 0.18 and std < 0.5:
            return MotionPrediction(
                VerticalMotion.LIFT, min(0.95, 0.6 + abs(slope) * 0.5), self.name
            )
        if abs(slope) >= 0.05 and std < 0.30:
            return MotionPrediction(
                VerticalMotion.ESCALATOR,
                min(0.9, 0.55 + abs(slope)),
                self.name,
            )
        if rising and std >= 0.12:
            return MotionPrediction(
                VerticalMotion.STAIRS_UP,
                min(0.9, 0.55 + abs(slope)),
                self.name,
            )
        if falling and std >= 0.12:
            return MotionPrediction(
                VerticalMotion.STAIRS_DOWN,
                min(0.9, 0.55 + abs(slope)),
                self.name,
            )
        if std < 0.12:
            return MotionPrediction(VerticalMotion.STILL, 0.6, self.name)
        return MotionPrediction(VerticalMotion.WALK, 0.6, self.name)


class MotionWindowBuffer:
    """Collect samples and emit a window every ``hop_s`` seconds."""

    def __init__(
        self,
        rate_hz: int = DEFAULT_RATE_HZ,
        window_s: float = DEFAULT_WINDOW_S,
        hop_s: float = DEFAULT_HOP_S,
    ) -> None:
        self.rate_hz = max(1, int(rate_hz))
        self.window_s = max(0.5, float(window_s))
        self.hop_s = max(0.1, float(hop_s))
        self._window = max(3, int(round(self.rate_hz * self.window_s)))
        self._hop = max(1, int(round(self.rate_hz * self.hop_s)))
        self._samples: deque[MotionSample] = deque(maxlen=self._window)
        self._since_emit = 0

    def add(self, sample: MotionSample) -> MotionWindow | None:
        self._samples.append(sample)
        self._since_emit += 1
        if len(self._samples) < self._window or self._since_emit < self._hop:
            return None
        self._since_emit = 0
        return MotionWindow(tuple(self._samples))

    def latest_window(self) -> MotionWindow | None:
        if len(self._samples) < self._window:
            return None
        return MotionWindow(tuple(self._samples))


class MotionPipeline:
    """Sample sink used by the app; emits a prediction at the hop rate."""

    def __init__(
        self,
        classifier: MotionClassifier | None = None,
        rate_hz: int = DEFAULT_RATE_HZ,
    ) -> None:
        self.buffer = MotionWindowBuffer(rate_hz=rate_hz)
        self.classifier: MotionClassifier = classifier or RuleBasedMotionClassifier()
        self.last = MotionPrediction(VerticalMotion.UNKNOWN, 0.0, "none")

    def add(self, sample: MotionSample) -> MotionPrediction | None:
        window = self.buffer.add(sample)
        if window is None:
            return None
        self.last = self.classifier.classify(window)
        return self.last


def motion_advice(motion: VerticalMotion) -> str:
    """One short safety sentence for a vertical-motion class."""
    if motion is VerticalMotion.LIFT:
        return "You are in a lift. Wait for the doors to open before stepping out."
    if motion is VerticalMotion.ESCALATOR:
        return "You are on an escalator. Hold the handrail."
    if motion in {VerticalMotion.STAIRS_UP, VerticalMotion.STAIRS_DOWN}:
        return "You are on stairs. Hold the handrail."
    return ""
