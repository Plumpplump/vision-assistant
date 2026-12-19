# Author: David Li, SISHK

"""Repair the transit words Parakeet most often mishears.

The ASR is trained on read English, not on Hong Kong place names or on a user
speaking through traffic. "Exit" arrives as *acid*, *essay*, *essence* or
*asset*; "bus stop" as *bust stop*. A language-model rescue is too slow and
too unpredictable for a one-word correction, so this is a deterministic,
domain-gated repair:

* only transit/place words are candidates;
* everyday object words and function words are protected (a cup stays a cup);
* a place cue must be present ("where", "sign", "bus", "station", ...), so a
  general question such as "what is acid?" is not rewritten to "what is exit?";
* the original transcript is preserved in the result for the log.

Pure python and no models.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .hotwords import repair_hotwords
from .lexicon import PLACE_CUES, canonical_object, object_words

WORD = re.compile(r"[A-Za-z']+")

# Observed or plausible mishearings. Multi-word variants are replaced first.
CONFUSIONS: dict[str, tuple[str, ...]] = {
    "exit": (
        "acid",
        "essay",
        "essence",
        "asset",
        "ex it",
        "eggs it",
        "exit's",
        "excite",
        "exsit",
        "exsid",
        "eggsit",
    ),
    "entrance": (
        "in trance",
        "entranced",
        "enterance",
        "in trans",
        "entrance's",
    ),
    "bus stop": (
        "bust stop",
        "buss stop",
        "bus top",
        "busstop",
        "bustop",
        "bus stop's",
    ),
    "mtr": (
        "m t r",
        "em tee are",
        "em t r",
        "empty are",
        "empty r",
        "m tr",
        "amt r",
    ),
    "station": ("station's", "stashion", "stashun"),
    "platform": ("plat form", "flat form", "platfom", "platform's"),
    "direction": ("direct shun", "direc shun", "direckshun"),
    "sign": ("sigh", "signed", "sine", "singe"),
    "turnstile": ("turn style", "turn steal", "turn stile"),
    "escalator": ("escape later", "escalater"),
    "concourse": ("con course", "con-course"),
    "ticket": ("ticked", "ticket's"),
    "toilet": ("toy let", "toyalet"),
}

# Words that must never be rewritten: they are real answers in this app, or
# rewriting them changes a command ("left" must not become "lift").
PROTECTED = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "am",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "you",
        "your",
        "i",
        "my",
        "me",
        "we",
        "it",
        "this",
        "that",
        "there",
        "here",
        "what",
        "where",
        "which",
        "who",
        "how",
        "why",
        "when",
        "please",
        "say",
        "read",
        "find",
        "look",
        "left",
        "right",
        "straight",
        "front",
        "ahead",
        "back",
        "up",
        "down",
        "near",
        "far",
        "close",
        "stop",
        "help",
        "mute",
        "quiet",
    }
) | object_words()

_VARIANTS: dict[str, str] = {
    variant.lower(): target for target, variants in CONFUSIONS.items() for variant in variants
}
_MULTIWORD = sorted(
    (variant for variant in _VARIANTS if " " in variant), key=len, reverse=True
)
_SINGLE_TARGETS = tuple(target for target in CONFUSIONS if " " not in target)
VALID_PLURALS = frozenset(
    {
        "exits",
        "entrances",
        "stations",
        "platforms",
        "directions",
        "signs",
        "tickets",
        "toilets",
        "buses",
        "trains",
    }
)


@dataclass(frozen=True)
class Correction:
    heard: str
    fixed: str
    reason: str = "transit vocabulary"


@dataclass(frozen=True)
class RepairResult:
    text: str
    corrections: tuple[Correction, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.corrections)

    def summary(self) -> str:
        return ", ".join(f"{item.heard} -> {item.fixed}" for item in self.corrections)


def repair_transcript(text: str, enabled: bool = True) -> RepairResult:
    """Correct only transit words in a place/sign question."""
    original = text or ""
    if not enabled or not original.strip():
        return RepairResult(original)

    tokens = [token.lower() for token in WORD.findall(original)]
    corrections: list[Correction] = []
    repaired = original

    if _has_place_cue(tokens) or _looks_like_this_question(tokens):
        for variant in _MULTIWORD:
            pattern = re.compile(rf"\b{re.escape(variant)}\b", re.IGNORECASE)

            def _replace(match: re.Match[str], target: str = _VARIANTS[variant]) -> str:
                corrections.append(Correction(match.group(0), target))
                return target

            repaired = pattern.sub(_replace, repaired)

        def _replace_token(match: re.Match[str]) -> str:
            heard = match.group(0)
            fixed = _correct_token(heard)
            if fixed is None:
                return heard
            corrections.append(Correction(heard, fixed))
            return _match_case(heard, fixed)

        repaired = WORD.sub(_replace_token, repaired)
        repaired = " ".join(repaired.split())

    # Then repair hotwords/commands: noisy ASR often wraps a known command in
    # extra words ("What is hearing is nine of them. What's behind me?") or
    # misspells a domain word by one edit ("behine" -> "behind").
    hot = repair_hotwords(repaired)
    if hot.changed and hot.text != repaired:
        for heard, fixed in hot.fixes:
            corrections.append(Correction(heard, fixed, "hotword repair"))
        repaired = hot.text
    return RepairResult(repaired, tuple(corrections))


def _has_place_cue(tokens: list[str]) -> bool:
    for token in tokens:
        if token in PLACE_CUES:
            return True
        # "where's" / "what's" are one token to the regex; compare the stem.
        stem = token.split("'", 1)[0]
        if stem != token and stem in PLACE_CUES:
            return True
    return False


def _looks_like_this_question(tokens: list[str]) -> bool:
    """``is this an essay`` is a place question; ``what is acid`` is not.

    Only an exact observed variant is repaired in this shape, and only after
    "is this"/"is that", so a general knowledge question is left alone.
    """
    if len(tokens) < 3 or len(tokens) > 6:
        return False
    if tokens[:2] not in (["is", "this"], ["is", "that"]):
        return False
    return any(token in _VARIANTS for token in tokens[2:])


def _correct_token(token: str) -> str | None:
    word = token.lower()
    if len(word) < 3 or word in PROTECTED or word in VALID_PLURALS:
        return None
    exact = _VARIANTS.get(word)
    if exact is not None:
        return exact
    if word in CONFUSIONS:
        return None

    best: tuple[int, str] | None = None
    for target in _SINGLE_TARGETS:
        if word == target:
            return None
        distance = _distance(word, target)
        for variant in CONFUSIONS[target]:
            if " " in variant:
                continue
            distance = min(distance, _distance(word, variant))
        limit = 1 if max(len(word), len(target)) <= 5 else 2
        if distance <= limit and (best is None or distance < best[0]):
            best = (distance, target)
    if best is None:
        return None
    fixed = best[1]
    # Never turn one valid object into another ("key" -> "keys").
    if canonical_object(word) == canonical_object(fixed):
        return None
    return fixed


def _match_case(heard: str, fixed: str) -> str:
    if heard.isupper() and len(heard) > 1:
        return fixed.upper()
    if heard[:1].isupper():
        return fixed[:1].upper() + fixed[1:]
    return fixed


def _distance(first: str, second: str) -> int:
    """Levenshtein distance; short strings only."""
    previous = list(range(len(second) + 1))
    for i, left in enumerate(first, 1):
        current = [i] + [0] * len(second)
        for j, right in enumerate(second, 1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (left != right),
            )
        previous = current
    return previous[-1]
