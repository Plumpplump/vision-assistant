# Author: David Li, SISHK

"""Coarse surface reading from ADE20K segmentation.

Only the lower-centre band is used, because that is where the user's next step
lands. The model is a hint, not a map: two classes that disagree, or a weak
share, become ``unknown`` rather than a confident "it is a pavement".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

ROAD_LABELS = frozenset({"road", "runway", "dirt track"})
PAVEMENT_LABELS = frozenset({"sidewalk", "path"})
STAIR_LABELS = frozenset({"stairs", "stairway", "escalator"})
INDOOR_LABELS = frozenset({"floor", "rug"})
DEFAULT_THRESHOLD = 0.30

KIND_SPEECH = {
    "road": "road",
    "pavement": "pavement or path",
    "stairs": "steps or a stairway",
    "indoor": "indoor floor",
    "unknown": "ground",
}


@dataclass(frozen=True)
class SurfaceReading:
    kind: str
    confidence: float = 0.0
    detail: str = ""

    @property
    def speech(self) -> str:
        return KIND_SPEECH.get(self.kind, "ground")


def _share(shares: Mapping[str, float], labels: frozenset[str]) -> float:
    return sum(
        float(value)
        for label, value in shares.items()
        if label.strip().lower() in labels
    )


def classify_surface(
    shares: Mapping[str, float],
    threshold: float = DEFAULT_THRESHOLD,
) -> SurfaceReading:
    """Map bottom-centre label shares to one coarse surface kind."""
    if not shares:
        return SurfaceReading("unknown", 0.0, "no labels")
    road = _share(shares, ROAD_LABELS)
    pavement = _share(shares, PAVEMENT_LABELS)
    stairs = _share(shares, STAIR_LABELS)
    indoor = _share(shares, INDOOR_LABELS)

    if stairs >= threshold:
        return SurfaceReading("stairs", min(0.95, stairs + 0.2), "steps dominate")
    if road >= threshold and pavement >= threshold:
        return SurfaceReading(
            "unknown",
            max(road, pavement),
            "road and pavement are both present",
        )
    if road >= threshold:
        return SurfaceReading("road", min(0.95, road + 0.2), "road dominates")
    if pavement >= threshold:
        return SurfaceReading(
            "pavement", min(0.95, pavement + 0.2), "pavement dominates"
        )
    if indoor >= threshold:
        return SurfaceReading("indoor", min(0.95, indoor + 0.2), "indoor floor")
    return SurfaceReading(
        "unknown",
        max(road, pavement, stairs, indoor),
        "no surface has a clear share",
    )
