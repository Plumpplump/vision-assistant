# Author: David Li, SISHK

"""Short track history: what each tracked object is doing over time.

YOLO answers "what is here". This module answers "is it moving, is it coming
toward me, and which way is it going?" from the tracker's stable ids. It uses
no model and is intentionally conservative: one sample is never enough, and
camera ego-motion raises the thresholds.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

from .distance import CameraModel, pan_of
from .types import Motion, Track

DEFAULT_MAX_AGE = 2.0
DEFAULT_MAX_SAMPLES = 10
DEFAULT_STILL_SPEED = 0.18  # m/s
DEFAULT_APPROACH_SPEED = 0.18  # m/s
DEFAULT_LATERAL_RATIO = 0.04  # frame widths per second
EGO_FACTOR = 2.0


@dataclass(frozen=True)
class TrackSample:
    timestamp: float
    center_x: float
    center_y: float
    distance_m: float | None


class TrackHistory:
    """Keeps a short window per track id and derives :class:`Motion`."""

    def __init__(
        self,
        max_age: float = DEFAULT_MAX_AGE,
        max_samples: int = DEFAULT_MAX_SAMPLES,
        still_speed: float = DEFAULT_STILL_SPEED,
        approach_speed: float = DEFAULT_APPROACH_SPEED,
        lateral_ratio: float = DEFAULT_LATERAL_RATIO,
    ) -> None:
        self.max_age = float(max_age)
        self.max_samples = max(2, int(max_samples))
        self.still_speed = float(still_speed)
        self.approach_speed = float(approach_speed)
        self.lateral_ratio = float(lateral_ratio)
        self._samples: dict[int, deque[TrackSample]] = {}

    def reset(self) -> None:
        self._samples.clear()

    def update(
        self,
        tracks: list[Track],
        frame_width: int,
        frame_height: int,
        camera: CameraModel,
        now: float | None = None,
        ego_moving: bool = False,
    ) -> list[Motion]:
        now = time.monotonic() if now is None else now
        seen: set[int] = set()
        motions: list[Motion] = []
        factor = EGO_FACTOR if ego_moving else 1.0
        for track in tracks:
            if not track.confirmed:
                continue
            seen.add(track.id)
            distance = camera.distance_m(
                track.box, frame_width, frame_height
            )
            samples = self._samples.setdefault(
                track.id, deque(maxlen=self.max_samples)
            )
            samples.append(
                TrackSample(
                    timestamp=now,
                    center_x=track.box.center_x,
                    center_y=track.box.center_y,
                    distance_m=distance,
                )
            )
            while samples and now - samples[0].timestamp > self.max_age:
                samples.popleft()
            motions.append(
                self._motion(
                    track,
                    list(samples),
                    frame_width,
                    frame_height,
                    factor,
                )
            )
        for track_id in list(self._samples):
            if track_id not in seen:
                del self._samples[track_id]
        motions.sort(key=lambda motion: motion.distance_m or 1e9)
        return motions

    def _motion(
        self,
        track: Track,
        samples: list[TrackSample],
        frame_width: int,
        frame_height: int,
        factor: float,
    ) -> Motion:
        pan = pan_of(track.box, frame_width)
        last = samples[-1]
        if len(samples) < 2 or frame_width <= 0 or frame_height <= 0:
            return Motion(
                track_id=track.id,
                label=track.label,
                box=track.box,
                distance_m=last.distance_m,
                pan=pan,
                confidence=0.0,
            )
        first = samples[0]
        dt = last.timestamp - first.timestamp
        if dt <= 0.05:
            return Motion(
                track_id=track.id,
                label=track.label,
                box=track.box,
                distance_m=last.distance_m,
                pan=pan,
                confidence=0.1,
            )

        dx = (last.center_x - first.center_x) / float(frame_width)
        dy = (last.center_y - first.center_y) / float(frame_height)
        lateral_rate = abs(dx) / dt
        displacement = (dx * dx + dy * dy) ** 0.5
        moving = displacement >= (0.025 if factor == 1.0 else 0.05)
        speed: float | None = None
        approaching = False
        direction = "still" if not moving else "unknown"

        if first.distance_m is not None and last.distance_m is not None:
            speed = abs(last.distance_m - first.distance_m) / dt
            approach_speed = (
                first.distance_m - last.distance_m
            ) / dt
            moving = moving or speed >= self.still_speed * factor
            approaching = approach_speed >= self.approach_speed * factor
            if approaching:
                direction = "toward"
            elif approach_speed <= -self.approach_speed * factor:
                direction = "away"
            elif lateral_rate >= self.lateral_ratio * factor:
                direction = "right" if dx > 0 else "left"
            elif not moving:
                direction = "still"
            elif dy > 0:
                direction = "toward"
            elif dy < 0:
                direction = "away"
        elif lateral_rate >= self.lateral_ratio * factor:
            direction = "right" if dx > 0 else "left"

        confidence = min(1.0, len(samples) / 4.0)
        if first.distance_m is None:
            confidence *= 0.6
        return Motion(
            track_id=track.id,
            label=track.label,
            box=track.box,
            distance_m=last.distance_m,
            pan=pan,
            speed_mps=speed,
            moving=moving,
            approaching=approaching,
            direction=direction,
            confidence=confidence,
        )
