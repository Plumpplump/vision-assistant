# Author: David Li, SISHK

"""Local image-reference gallery for city/landmark and bus-stop checks.

The references are MobileCLIP2 embeddings built by
``tools/build_reference_gallery.py`` from ``sample_photos/``. Only the
embeddings and a small manifest are bundled; the source photos are not.

This is deliberately a small nearest-neighbour gallery, not a classifier: it
answers "does this look more like the reference skyline than the reference
lamp?" and abstains when the score is weak.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from adapters.paths import assets_dir
from adapters.models.clip import ClipSearch

DEFAULT_SCORE = 0.35


@dataclass(frozen=True)
class GalleryMatch:
    label: str
    kind: str
    score: float
    file: str


@dataclass(frozen=True)
class ContextMatch:
    kind: str
    label: str
    score: float
    margin: float
    second_kind: str
    second_score: float
    confident: bool


class ReferenceGallery:
    name = "reference-gallery"

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = (
            Path(directory) if directory else assets_dir() / "vision"
        )
        self._embeddings: np.ndarray | None = None
        self._entries: list[dict[str, str]] = []
        self._error: str | None = None

    @property
    def error(self) -> str | None:
        if self._error:
            return self._error
        missing = [
            name
            for name in ("reference_gallery.npz", "manifest.json")
            if not (self.directory / name).is_file()
        ]
        if missing:
            return (
                f"Reference gallery incomplete under {self.directory}: "
                + ", ".join(missing)
            )
        return None

    def available(self) -> bool:
        return self.error is None

    def load(self) -> None:
        if self._embeddings is not None:
            return
        if self.error:
            raise RuntimeError(self.error)
        data = np.load(self.directory / "reference_gallery.npz")
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        manifest = json.loads(
            (self.directory / "manifest.json").read_text(encoding="utf-8")
        )
        entries = list(manifest.get("entries", []))
        if embeddings.ndim != 2 or len(entries) != embeddings.shape[0]:
            raise RuntimeError("Reference gallery shape/manifest mismatch")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self._embeddings = embeddings / np.maximum(norms, 1e-6)
        self._entries = entries

    def best(
        self,
        image: np.ndarray,
        clip: ClipSearch,
        kind: str | None = None,
        min_score: float = 0.0,
        kinds: set[str] | None = None,
    ) -> GalleryMatch | None:
        try:
            self.load()
        except Exception as exc:
            self._error = str(exc)
            return None
        assert self._embeddings is not None
        wanted = set(kinds) if kinds else ({kind} if kind else None)
        if wanted is not None:
            indices = [
                index
                for index, entry in enumerate(self._entries)
                if entry.get("kind") in wanted
            ]
            if not indices:
                return None
        else:
            indices = list(range(len(self._entries)))
        query = clip.encode_image(image)
        scores = self._embeddings[indices] @ query
        best_index = int(np.argmax(scores))
        score = float(scores[best_index])
        if score < min_score:
            return None
        entry = self._entries[indices[best_index]]
        return GalleryMatch(
            label=entry.get("label", "a reference place"),
            kind=entry.get("kind", ""),
            score=score,
            file=entry.get("file", ""),
        )

    def classify(
        self,
        image: np.ndarray,
        clip: ClipSearch,
        kinds: set[str],
        min_score: float = 0.55,
        min_margin: float = 0.03,
    ) -> ContextMatch | None:
        """Return the best kind, its margin over the runner-up, and confidence.

        This is the general path for confusable classes (promenade/road,
        bus_stop/lamp). A low margin is an abstention, not a guess.
        """
        matches = self.scores(image, clip, kinds=kinds)
        if not matches:
            return None
        best_by_kind: dict[str, GalleryMatch] = {}
        for match in matches:
            if match.kind not in best_by_kind:
                best_by_kind[match.kind] = match
        ordered = sorted(
            best_by_kind.values(), key=lambda match: match.score, reverse=True
        )
        if not ordered:
            return None
        top = ordered[0]
        second = ordered[1] if len(ordered) > 1 else None
        second_score = second.score if second is not None else 0.0
        margin = top.score - second_score
        return ContextMatch(
            kind=top.kind,
            label=top.label,
            score=top.score,
            margin=margin,
            second_kind=second.kind if second is not None else "",
            second_score=second_score,
            confident=top.score >= min_score and margin >= min_margin,
        )

    def scores_for_embedding(
        self,
        query: np.ndarray,
        kind: str | None = None,
        kinds: set[str] | None = None,
    ) -> list[GalleryMatch]:
        """Score a ready MobileCLIP2 image embedding (no extra image encode)."""
        try:
            self.load()
        except Exception:
            return []
        assert self._embeddings is not None
        query = np.asarray(query, dtype=np.float32)
        scores = self._embeddings @ query
        wanted = set(kinds) if kinds else ({kind} if kind else None)
        matches: list[GalleryMatch] = []
        for index, score in enumerate(scores):
            entry = self._entries[index]
            if wanted is not None and entry.get("kind") not in wanted:
                continue
            matches.append(
                GalleryMatch(
                    label=entry.get("label", ""),
                    kind=entry.get("kind", ""),
                    score=float(score),
                    file=entry.get("file", ""),
                )
            )
        matches.sort(key=lambda match: match.score, reverse=True)
        return matches

    def scores(
        self,
        image: np.ndarray,
        clip: ClipSearch,
        kind: str | None = None,
        kinds: set[str] | None = None,
    ) -> list[GalleryMatch]:
        query = clip.encode_image(image)
        return self.scores_for_embedding(query, kind=kind, kinds=kinds)
