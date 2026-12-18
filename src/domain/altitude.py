# Author: David Li, SISHK

"""Floor and altitude policy.

The useful signal for "am I on a high floor?" is a barometer, not a vision
model. Differential barometry resolves floor changes to well under a metre;
GPS altitude is too noisy indoors and a camera cannot see a floor number
reliably. Flet 1.1.4 exposes ``ft.Barometer`` on mobile, so the adapter belongs
there and this module stays pure python.

If a model is ever added, it should be a tiny 1D classifier over
barometer + accelerometer windows (still / stairs / lift / escalator), not a
language or vision model. The deterministic state machine below is the safe
first version and is what the tests exercise.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from enum import Enum

from .motion import VerticalMotion

# Standard-atmosphere constants. Pressure is in hPa, altitude in metres.
SEA_LEVEL_HPA = 1013.25
DEFAULT_FLOOR_HEIGHT_M = 3.0
DEFAULT_HIGH_FLOOR = 3
GROUND_SLACK_M = 1.0
FLOOR_HYSTERESIS_M = 0.8


def pressure_to_altitude(pressure_hpa: float) -> float:
    """ISA barometric formula (good enough for floor changes, not surveying)."""
    return 44330.0 * (1.0 - (pressure_hpa / SEA_LEVEL_HPA) ** (1.0 / 5.255))


class FloorBand(str, Enum):
    GROUND = "ground"
    LOW = "low"
    HIGH = "high"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class AltitudeReading:
    altitude_m: float | None
    accuracy_m: float | None = None
    source: str = "barometer"
    timestamp: float = 0.0

    @classmethod
    def from_pressure(
        cls,
        pressure_hpa: float,
        accuracy_m: float | None = None,
        timestamp: float = 0.0,
    ) -> "AltitudeReading":
        return cls(
            altitude_m=pressure_to_altitude(pressure_hpa),
            accuracy_m=accuracy_m,
            source="barometer",
            timestamp=timestamp,
        )


@dataclass(frozen=True)
class FloorState:
    floor: int | None
    band: FloorBand
    altitude_m: float | None
    confidence: float = 0.0
    motion: VerticalMotion = VerticalMotion.UNKNOWN

    @property
    def is_high(self) -> bool:
        return self.band is FloorBand.HIGH

    @property
    def known(self) -> bool:
        return self.floor is not None


@dataclass
class FloorEstimator:
    """Median-filtered relative altitude with floor hysteresis.

    The ground reference is the first trustworthy reading, or an explicit
    calibration. Until then the band is UNKNOWN, so a cold start cannot tell a
    blind user to "go down" based on a random pressure sample.
    """

    ground_altitude_m: float | None = None
    floor_height_m: float = DEFAULT_FLOOR_HEIGHT_M
    high_floor: int = DEFAULT_HIGH_FLOOR
    window: int = 5
    stale_seconds: float = 30.0

    _readings: deque[tuple[float, float]] = None  # type: ignore[assignment]
    _floor: int | None = None
    _band: FloorBand = FloorBand.UNKNOWN
    _confidence: float = 0.0
    _last_at: float = 0.0
    _motion: VerticalMotion = VerticalMotion.UNKNOWN

    def __post_init__(self) -> None:
        self._readings = deque(maxlen=max(1, int(self.window)))

    # ------------------------------------------------------------- calibration

    def calibrate(self, altitude_m: float) -> None:
        self.ground_altitude_m = float(altitude_m)
        self._floor = 0
        self._band = FloorBand.GROUND
        self._confidence = 1.0

    def override_floor(self, floor: int, confidence: float = 0.8) -> None:
        """Use an absolute observation (an OCR floor sign) as a correction."""
        self._floor = int(floor)
        if floor <= 0:
            self._band = FloorBand.GROUND
        elif floor >= self.high_floor:
            self._band = FloorBand.HIGH
        else:
            self._band = FloorBand.LOW
        self._confidence = max(0.0, min(1.0, float(confidence)))
        self._last_at = time.monotonic()

    def observe_motion(self, motion: VerticalMotion) -> FloorState:
        self._motion = motion
        return self.state()

    def reset(self) -> None:
        self.ground_altitude_m = None
        self._readings.clear()
        self._floor = None
        self._band = FloorBand.UNKNOWN
        self._confidence = 0.0
        self._last_at = 0.0
        self._motion = VerticalMotion.UNKNOWN

    # --------------------------------------------------------------- observation

    def observe(
        self,
        reading: AltitudeReading | float | None,
        now: float | None = None,
    ) -> FloorState:
        now = time.monotonic() if now is None else now
        if reading is None:
            return self.state(now)
        if isinstance(reading, (int, float)):
            reading = AltitudeReading(altitude_m=float(reading), timestamp=now)
        if reading.altitude_m is None:
            return self.state(now)
        # A wildly inaccurate fix is worse than no fix.
        if reading.accuracy_m is not None and reading.accuracy_m > 15.0:
            return self.state(now)

        altitude = float(reading.altitude_m)
        self._readings.append((now, altitude))
        self._last_at = now
        if self.ground_altitude_m is None:
            self.calibrate(altitude)
        relative = self._median_altitude(now) - float(self.ground_altitude_m)
        raw_floor = int(round(relative / max(1.0, self.floor_height_m)))

        # Hysteresis: a 0.8 m band around the current floor stops the estimate
        # flickering between "ground" and "first" while the lift doors move.
        if self._floor is not None:
            lower = (self._floor - 0.5) * self.floor_height_m - FLOOR_HYSTERESIS_M
            upper = (self._floor + 0.5) * self.floor_height_m + FLOOR_HYSTERESIS_M
            if lower <= relative <= upper:
                raw_floor = self._floor

        self._floor = raw_floor
        if raw_floor <= 0 and abs(relative) <= GROUND_SLACK_M:
            self._band = FloorBand.GROUND
        elif raw_floor >= self.high_floor:
            self._band = FloorBand.HIGH
        else:
            self._band = FloorBand.LOW

        # Confidence grows with a full window and a good accuracy figure.
        sample_confidence = min(1.0, len(self._readings) / max(1, self.window))
        if reading.accuracy_m is not None:
            sample_confidence *= max(0.2, 1.0 - reading.accuracy_m / 15.0)
        self._confidence = sample_confidence
        return self.state(now)

    def _median_altitude(self, now: float) -> float:
        recent = [
            altitude
            for timestamp, altitude in self._readings
            if now - timestamp <= self.stale_seconds
        ]
        if not recent:
            return self._readings[-1][1]
        ordered = sorted(recent)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2.0

    def state(self, now: float | None = None) -> FloorState:
        now = time.monotonic() if now is None else now
        if self._readings and now - self._last_at > self.stale_seconds:
            return FloorState(
                floor=self._floor,
                band=FloorBand.UNKNOWN,
                altitude_m=None,
                confidence=0.0,
                motion=self._motion,
            )
        altitude = self._readings[-1][1] if self._readings else None
        return FloorState(
            floor=self._floor,
            band=self._band,
            altitude_m=altitude,
            confidence=self._confidence,
            motion=self._motion,
        )


def floor_advice(
    state: FloorState,
    destination_floor: int = 0,
    route_uses_lift: bool = False,
    start_floor: int = 0,
) -> str:
    """One short sentence for a high-floor start, or an empty string.

    The rule is deliberately conservative: there is no advice when the floor
    is unknown, because a wrong "go down" at a station mezzanine is worse than
    saying nothing. Asking for a lift/exit is always safe.
    """
    if not state.known:
        if destination_floor > start_floor:
            if route_uses_lift:
                return "The route uses the lift. Ask where it is."
            return "Ask where the lift is."
        return ""
    floor = state.floor or 0
    if not state.is_high:
        return ""
    if floor > start_floor:
        if destination_floor > start_floor and route_uses_lift:
            return (
                f"You are on floor {floor}. Go down to floor {start_floor}, "
                f"then take the lift to floor {destination_floor}."
            )
        if start_floor == 0:
            return (
                f"You are about {floor} floors up. Go down to the ground floor "
                "first, and ask where the lift or exit is."
            )
        return (
            f"You are on floor {floor}. Go down to floor {start_floor} first, "
            "and ask where the lift or exit is."
        )
    if floor < start_floor:
        return f"You are on floor {floor}. Go up to floor {start_floor} first."
    return ""
