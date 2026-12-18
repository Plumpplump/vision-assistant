# Author: David Li, SISHK

"""Tilt-compensated compass heading.

The magnetometer alone is only correct when the phone is flat. The
accelerometer supplies roll/pitch so the magnetic vector can be projected onto
the horizontal plane. A short circular filter removes jitter without averaging
across north (350° and 10° must average to 0°, not 180°).

Pure python; the Flet sensor service lives in ``ui/app.py``.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

# Hong Kong is roughly 2.5° west in 2026. East declination is positive, so
# true north = magnetic north + declination.
HONG_KONG_DECLINATION_DEG = -2.5

COMPASS_POINTS = (
    "north",
    "north-east",
    "east",
    "south-east",
    "south",
    "south-west",
    "west",
    "north-west",
)


@dataclass(frozen=True)
class HeadingReading:
    heading_deg: float
    accuracy_deg: float | None = None
    source: str = "magnetometer"
    timestamp: float = 0.0

    @property
    def compass(self) -> str:
        return compass_point(self.heading_deg)


def compass_point(heading_deg: float) -> str:
    return COMPASS_POINTS[int(round((heading_deg % 360.0) / 45.0)) % 8]


def heading_from_magnetometer(
    mx: float,
    my: float,
    mz: float,
    ax: float,
    ay: float,
    az: float,
    declination_deg: float = 0.0,
    offset_deg: float = 0.0,
) -> float:
    """Magnetic field + gravity -> true heading, 0° = north, 90° = east.

    Standard tilt-compensated compass equations. Device axis conventions vary,
    so ``offset_deg`` is the user-facing calibration knob; do not hide a
    systematic error in the graph or the route instructions.
    """
    roll = math.atan2(ay, az)
    pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
    xh = mx * math.cos(pitch) + mz * math.sin(pitch)
    yh = (
        mx * math.sin(roll) * math.sin(pitch)
        + my * math.cos(roll)
        - mz * math.sin(roll) * math.cos(pitch)
    )
    return (
        math.degrees(math.atan2(-yh, xh))
        + float(declination_deg)
        + float(offset_deg)
    ) % 360.0


@dataclass
class HeadingFilter:
    """Circular mean of recent headings, weighted towards the latest sample."""

    window: int = 8
    min_accuracy_deg: float = 60.0

    _samples: deque[tuple[float, float]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._samples = deque(maxlen=max(1, int(self.window)))

    def add(
        self,
        heading_deg: float,
        accuracy_deg: float | None = None,
        timestamp: float = 0.0,
    ) -> HeadingReading:
        if accuracy_deg is not None and accuracy_deg > self.min_accuracy_deg:
            return self.last or HeadingReading(
                heading_deg=heading_deg % 360.0,
                accuracy_deg=accuracy_deg,
                timestamp=timestamp,
            )
        self._samples.append((heading_deg % 360.0, timestamp))
        heading = self.value()
        accuracy = accuracy_deg
        if accuracy is None and len(self._samples) > 1:
            accuracy = self.spread()
        return HeadingReading(
            heading_deg=heading,
            accuracy_deg=accuracy,
            timestamp=timestamp,
        )

    def value(self) -> float:
        if not self._samples:
            return 0.0
        sx = sum(math.cos(math.radians(heading)) for heading, _ in self._samples)
        sy = sum(math.sin(math.radians(heading)) for heading, _ in self._samples)
        return math.degrees(math.atan2(sy, sx)) % 360.0

    def spread(self) -> float:
        if len(self._samples) < 2:
            return 0.0
        mean = self.value()
        deltas = [
            abs((heading - mean + 540.0) % 360.0 - 180.0)
            for heading, _ in self._samples
        ]
        return sum(deltas) / len(deltas)

    @property
    def last(self) -> HeadingReading | None:
        if not self._samples:
            return None
        heading, timestamp = self._samples[-1]
        return HeadingReading(heading_deg=heading, timestamp=timestamp)

    def reset(self) -> None:
        self._samples.clear()
