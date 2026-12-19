# Author: David Li, SISHK

"""Local room classification with MobileCLIP2-S2 + the reference gallery.

Text prompts cover everyday room types (toilet/bathroom, kitchen, bedroom,
living room, study/office, corridor, ...) and the reference gallery can add
strong evidence for photographed examples such as sample_photos/Toilet.  The
result is intentionally one best room kind with a margin; a weak or ambiguous
frame abstains so the VLM can still describe it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from domain.rooms import ROOM_SPECS, room_label


@dataclass(frozen=True)
class RoomMatch:
    kind: str
    label: str
    score: float
    margin: float
    second_kind: str
    second_score: float
    confident: bool
    source: str = "text"


class RoomClassifier:
    name = "room-classifier"
    DEFAULT_MIN_SCORE = 0.23
    DEFAULT_MIN_MARGIN = 0.03
    # Image-image similarities from the local reference photos are much
    # stronger than image-text similarities; only trust references above this.
    REFERENCE_TRUST = 0.45
    # A strong match to an outdoor reference (city/road/bus stop/promenade)
    # means this is not an indoor room; do not guess a room from text prompts.
    SCENE_SUPPRESS = 0.55
    NON_ROOM_KINDS = frozenset(
        {"city", "landmark", "bus_stop", "lamp", "promenade", "road"}
    )

    def __init__(
        self,
        min_score: float = DEFAULT_MIN_SCORE,
        min_margin: float = DEFAULT_MIN_MARGIN,
    ) -> None:
        self.min_score = min_score
        self.min_margin = min_margin

    @staticmethod
    def _text_score(query: np.ndarray, clip, kind: str) -> float:
        spec = ROOM_SPECS[kind]
        values = [
            float(np.dot(query, clip.embed_prompt(prompt)))
            for prompt in spec.prompts
        ]
        return max(values) if values else 0.0

    def classify(self, image: np.ndarray, clip, gallery=None) -> RoomMatch | None:
        if clip is None or not clip.available():
            return None
        if not hasattr(clip, "encode_image") or not hasattr(clip, "embed_prompt"):
            return None
        query = clip.encode_image(image)
        scores: dict[str, float] = {}
        sources: dict[str, str] = {}
        for kind in ROOM_SPECS:
            scores[kind] = self._text_score(query, clip, kind)
            sources[kind] = "text"

        # Strong nearest-neighbour evidence from photographed room examples
        # (e.g. sample_photos/Toilet).  Requires a method added to
        # ReferenceGallery; ignored when the gallery is unavailable.
        best_scene = 0.0
        if gallery is not None and getattr(gallery, "available", lambda: False)():
            try:
                matches = gallery.scores_for_embedding(query)
                for match in matches:
                    if match.kind in self.NON_ROOM_KINDS:
                        best_scene = max(best_scene, match.score)
                        continue
                    if match.kind not in scores:
                        continue
                    if match.score < self.REFERENCE_TRUST:
                        continue
                    if match.score > scores[match.kind]:
                        scores[match.kind] = match.score
                        sources[match.kind] = "reference"
            except Exception:
                pass

        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if not ordered:
            return None
        top_kind, top_score = ordered[0]
        if len(ordered) > 1:
            second_kind, second_score = ordered[1]
        else:
            second_kind, second_score = "", 0.0
        margin = top_score - second_score
        confident = (
            top_score >= self.min_score
            and margin >= self.min_margin
            and best_scene < self.SCENE_SUPPRESS
        )
        return RoomMatch(
            kind=top_kind,
            label=room_label(top_kind),
            score=float(top_score),
            margin=float(margin),
            second_kind=second_kind,
            second_score=float(second_score),
            confident=bool(confident),
            source=sources.get(top_kind, "text"),
        )
