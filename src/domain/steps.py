# Author: David Li, SISHK

"""Simple step detector for the no-GPS walker.

The phone accelerometer reports gravity plus gait. A low-passed dynamic
magnitude with hysteresis detects footfalls; distance is steps × step length.
This is deliberately not a dead-reckoning model: it is a coarse advance for the
route engine, and the user can always ask “how far?” or stop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class StepDetector:
    threshold: float = 0.65       # m/s² above gravity
    release: float = 0.30         # re-arm below this
    min_interval_s: float = 0.28  # reject double-counting one footfall
    smoothing: float = 0.3

    _filtered: float = 0.0
    _last_step: float = -1e9
    _armed: bool = True
    steps: int = 0

    def add(self, ax: float, ay: float, az: float, timestamp: float) -> bool:
        magnitude = math.sqrt(ax * ax + ay * ay + az * az)
        dynamic = magnitude - 9.81
        self._filtered += self.smoothing * (dynamic - self._filtered)
        if (
            self._armed
            and self._filtered >= self.threshold
            and timestamp - self._last_step >= self.min_interval_s
        ):
            self._armed = False
            self._last_step = timestamp
            self.steps += 1
            return True
        if self._filtered <= self.release:
            self._armed = True
        return False

    def reset(self) -> None:
        self._filtered = 0.0
        self._last_step = -1e9
        self._armed = True
        self.steps = 0
