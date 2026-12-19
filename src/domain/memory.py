# Author: David Li, SISHK

"""Short conversation memory.

The user talks about what they just asked about: "describe it", "where is it",
"which direction is this exit?". Resolving those words against the current
frame alone is wrong — the largest box may be a chair, not the cup they just
asked about. This module keeps a small, expiring record of:

* scene objects seen recently (fallback for "it" when nothing was discussed);
* the last object/sign/place the assistant answered about (primary "it");
* the last few turns, so the harness can carry context.

Pure python: no models, no OpenCV, no Flet. ``now`` is injectable for tests.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .lexicon import canonical_object
from .types import Band, Box, SceneItem

DEFAULT_MAX_AGE = 90.0
DEFAULT_MAX_TURNS = 12

_ARTICLES = ("a ", "an ", "the ", "my ", "your ", "this ", "that ")


@dataclass(frozen=True)
class Referent:
    """Something the user and assistant can both point at."""

    kind: str               # "object" | "person" | "sign" | "place" | "count" | "text"
    label: str              # spoken label, e.g. "cup" or "MTR exit sign"
    box: Box | None = None
    position: str = "ahead"
    distance_m: float | None = None
    band: Band | None = None
    detail: str = ""        # sign destination / station name / answer text
    at: float = 0.0

    def fresh(self, now: float, max_age: float = DEFAULT_MAX_AGE) -> bool:
        return now - self.at <= max_age


@dataclass(frozen=True)
class Turn:
    heard: str
    answer: str
    intent: str = ""
    at: float = 0.0


@dataclass
class ConversationMemory:
    max_age: float = DEFAULT_MAX_AGE
    max_turns: int = DEFAULT_MAX_TURNS
    _scene: dict[str, Referent] = field(default_factory=dict)
    _prominent: str = ""
    _last: Referent | None = None
    _last_query: Referent | None = None
    _by_kind: dict[str, Referent] = field(default_factory=dict)
    _turns: list[Turn] = field(default_factory=list)

    # ------------------------------------------------------------- observation

    def observe(self, items: list[SceneItem], now: float | None = None) -> None:
        """Record the latest scene. Does not overwrite a conversational "it"."""
        now = time.monotonic() if now is None else now
        if not items:
            self._scene.clear()
            self._prominent = ""
            return
        current: dict[str, Referent] = {}
        for item in items:
            current[item.label] = Referent(
                kind="object",
                label=item.label,
                box=item.box,
                position=item.position,
                distance_m=item.distance_m,
                band=item.band,
                at=now,
            )
        self._scene = current
        self._prominent = max(items, key=lambda item: item.ratio).label

    def remember(
        self,
        referent: Referent,
        now: float | None = None,
        primary: bool = True,
    ) -> Referent:
        """Make ``referent`` the thing "it" means for the next few seconds.

        ``primary=False`` stores contextual memory (for example a count result)
        without replacing what "it"/"describe it" currently points at.
        """
        now = time.monotonic() if now is None else now
        if not referent.at:
            referent = Referent(
                kind=referent.kind,
                label=referent.label,
                box=referent.box,
                position=referent.position,
                distance_m=referent.distance_m,
                band=referent.band,
                detail=referent.detail,
                at=now,
            )
        if primary:
            self._last = referent
        self._by_kind[referent.kind] = referent
        if referent.kind in {"object", "person"}:
            self._scene[referent.label] = referent
        return referent

    def remember_query(
        self, label: str, now: float | None = None
    ) -> Referent | None:
        """Remember the object the user just asked about, even if not found.

        "Can you see cups on the table?" -> (no cups yet) -> "How many?" still
        needs the noun "cup", so the query target is stored separately and does
        not replace the primary "it" referent.
        """
        now = time.monotonic() if now is None else now
        cleaned = canonical_object(label) or " ".join((label or "").lower().split())
        if not cleaned:
            return None
        referent = Referent(kind="query", label=cleaned, at=now)
        self._last_query = referent
        return referent

    def last_query(self, now: float | None = None) -> Referent | None:
        now = time.monotonic() if now is None else now
        if self._last_query is not None and self._last_query.fresh(
            now, self.max_age
        ):
            return self._last_query
        return None

    def count_referent(self, now: float | None = None) -> Referent | None:
        """The freshest noun a bare "How many?" can refer to."""
        now = time.monotonic() if now is None else now
        candidates = [
            referent
            for referent in (
                self._last_query,
                self._by_kind.get("count"),
                self._last,
            )
            if referent is not None
            and referent.label
            and referent.kind not in {"sign", "place"}
            and referent.fresh(now, self.max_age)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda referent: referent.at)

    def note_turn(
        self,
        heard: str,
        answer: str,
        intent: str = "",
        now: float | None = None,
    ) -> None:
        now = time.monotonic() if now is None else now
        self._turns.append(Turn(heard=heard, answer=answer, intent=intent, at=now))
        if len(self._turns) > self.max_turns:
            self._turns = self._turns[-self.max_turns :]

    # ---------------------------------------------------------------- queries

    def last(self, kind: str | None = None, now: float | None = None) -> Referent | None:
        now = time.monotonic() if now is None else now
        referent = self._by_kind.get(kind) if kind else self._last
        if referent is not None and referent.fresh(now, self.max_age):
            return referent
        return None

    def resolve(self, reference: str, now: float | None = None) -> Referent | None:
        """Resolve "it", "there", "the sign", an exit letter, or a label."""
        now = time.monotonic() if now is None else now
        word = _clean(reference)
        if not word:
            return self.last(now=now)

        # A pronoun means the last thing discussed; with no conversation yet,
        # fall back to the most prominent current object.
        if word in {"it", "this", "that", "these", "those", "there"}:
            if self._last is not None and self._last.fresh(now, self.max_age):
                return self._last
            return self._scene.get(self._prominent)

        # Person pronouns follow the last person the conversation was about
        # ("who is behind me?" -> "describe him" -> "what is he doing?").
        if word in {"he", "him", "she", "her", "they", "them", "himself", "herself", "themselves"}:
            person = self._by_kind.get("person")
            if person is not None and person.fresh(now, self.max_age):
                return person
            if (
                self._last is not None
                and self._last.kind == "person"
                and self._last.fresh(now, self.max_age)
            ):
                return self._last
            scene_person = self._scene.get("person")
            if scene_person is not None and scene_person.fresh(now, self.max_age):
                return scene_person
            return None

        if word.startswith(("exit", "the exit", "this exit", "that exit")):
            exit_referent = self._by_kind.get("sign")
            if exit_referent and "exit" in exit_referent.label.lower():
                if exit_referent.fresh(now, self.max_age):
                    return exit_referent
            return self.last("sign", now=now)

        if "bus stop" in word or word == "bus":
            place = self._by_kind.get("place")
            if place and "bus" in (place.label + " " + place.detail).lower():
                if place.fresh(now, self.max_age):
                    return place
            return self.last("place", now=now)

        if word in {"sign", "the sign", "this sign", "that sign"}:
            return self.last("sign", now=now)

        if word in {"station", "mtr", "the station", "the mtr"}:
            place = self._by_kind.get("place")
            if place and place.fresh(now, self.max_age):
                return place

        # Explicit label ("the cup") wins over the last referent.
        canonical = canonical_object(word)
        exact = self._scene.get(word) or self._scene.get(canonical)
        if exact is not None:
            return exact
        for label, referent in self._scene.items():
            if canonical_object(label) == canonical:
                return referent

        # "the second chair" is out of scope, but a token overlap catches
        # "the exit sign" against "MTR exit sign".
        tokens = set(word.split())
        for referent in [self._last, *self._scene.values()]:
            if referent is None or not referent.fresh(now, self.max_age):
                continue
            label_tokens = set(referent.label.lower().split())
            if tokens and tokens <= label_tokens:
                return referent
        return None

    @property
    def turns(self) -> list[Turn]:
        return list(self._turns)

    def clear(self) -> None:
        self._scene.clear()
        self._prominent = ""
        self._last = None
        self._last_query = None
        self._by_kind.clear()
        self._turns.clear()


def _clean(reference: str) -> str:
    word = " ".join((reference or "").lower().strip().split())
    if word in {"a", "an", "the"}:
        return ""
    changed = True
    while changed:
        changed = False
        for article in _ARTICLES:
            if word.startswith(article):
                word = word[len(article):].strip()
                changed = True
    return word
