# Author: David Li, SISHK

"""Turn a relative depth map into a conservative ground cue.

Depth Anything returns relative depth where larger values are closer. A sharp
change down the lower-centre profile is a ground discontinuity: a drop means a
step/edge down, a rise means a step up or an obstacle. This is a hint, not a
measurement; callers must not turn it into "safe to walk".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

DEPTH_CORRIDOR = (0.35, 0.65)
DEPTH_LOWER = 0.55
MIN_CHANGE = 0.25
SMOOTH = 3


@dataclass(frozen=True)
class DepthCue:
    kind: str  # flat | edge_down | rise | unknown
    confidence: float = 0.0
    detail: str = ""


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def analyze_depth(
    depth: Sequence[Sequence[float]],
    corridor: tuple[float, float] = DEPTH_CORRIDOR,
    lower: float = DEPTH_LOWER,
    min_change: float = MIN_CHANGE,
) -> DepthCue:
    """Classify the lower-centre depth profile."""
    try:
        height = len(depth)
        width = len(depth[0]) if height else 0
    except (TypeError, IndexError):
        return DepthCue("unknown", 0.0, "depth map is empty")
    if height < 16 or width < 16:
        return DepthCue("unknown", 0.0, "depth map is too small")

    values = [
        float(depth[y][x])
        for y in range(height)
        for x in range(width)
    ]
    low = min(values)
    high = max(values)
    if high - low <= 1e-6:
        return DepthCue("unknown", 0.0, "depth has no range")

    x1 = max(0, int(width * corridor[0]))
    x2 = min(width, int(width * corridor[1]))
    y1 = max(0, int(height * lower))
    if x2 <= x1 or y1 >= height:
        return DepthCue("unknown", 0.0, "corridor is empty")

    profile = [
        _mean(
            [
                (float(depth[y][x]) - low) / (high - low)
                for x in range(x1, x2)
            ]
        )
        for y in range(y1, height)
    ]
    if len(profile) < SMOOTH + 1:
        return DepthCue("unknown", 0.0, "profile is too short")
    smooth = [
        _mean(profile[index : index + SMOOTH])
        for index in range(len(profile) - SMOOTH + 1)
    ]
    diffs = [
        smooth[index + 1] - smooth[index]
        for index in range(len(smooth) - 1)
    ]
    drop = min(diffs)
    rise = max(diffs)
    if drop <= -min_change:
        confidence = min(0.95, 0.5 + abs(drop))
        return DepthCue("edge_down", confidence, f"depth drops {abs(drop):.2f}")
    if rise >= min_change:
        confidence = min(0.95, 0.5 + abs(rise))
        return DepthCue("rise", confidence, f"depth rises {rise:.2f}")
    return DepthCue("flat", 0.45, "no sharp ground change")
