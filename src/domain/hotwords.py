# Author: David Li, SISHK

"""Deterministic hotword repair for noisy/partial ASR transcripts.

Parakeet is good on clean sentences but a short command from a quiet or distant
speaker can arrive as a long, garbled sentence that still contains the command
("What is hearing is nine of them. What's behind me? What's behind me?") or
with a domain word one edit away from the right one ("what is behine me").

This module is deliberately conservative and offline:

1. If the transcript already parses as an intent, leave it untouched.
2. Repair a small set of hotword phrase patterns and one-edit domain words,
   but only keep a rewrite when the result actually parses as an intent.
3. For short noisy transcripts (<= 18 words, the same hands-free length limit),
   extract a recognised command clause from a multi-clause transcript.
4. Longer text is never rewritten, so background conversation that happens to
   contain a command phrase is still ignored.

No models, no network; pure Python.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .intents import Intent, parse
from .lexicon import object_words

MAX_REPAIR_WORDS = 18

WORD = re.compile(r"[A-Za-z']+")

# Domain words that are worth one-edit repair. Only words of length >= 5 are
# included so short function words cannot be rewritten accidentally.
HOTWORDS: frozenset[str] = frozenset(
    {
        "above",
        "alarm",
        "alerts",
        "around",
        "back",
        "bag",
        "bathroom",
        "bed",
        "bedroom",
        "behind",
        "beside",
        "blinds",
        "book",
        "books",
        "bookshelf",
        "bookcase",
        "bottle",
        "bowl",
        "bright",
        "cabinet",
        "camera",
        "ceiling",
        "chair",
        "chairs",
        "clock",
        "closed",
        "colour",
        "color",
        "couch",
        "count",
        "counter",
        "countertop",
        "cover",
        "crossing",
        "crosswalk",
        "crowded",
        "cup",
        "cupboard",
        "cups",
        "curtain",
        "curtains",
        "dark",
        "describe",
        "desk",
        "dim",
        "dining",
        "direction",
        "dirty",
        "disable",
        "dishwasher",
        "door",
        "doorway",
        "drawer",
        "environment",
        "empty",
        "entrance",
        "exit",
        "expire",
        "expiry",
        "falling",
        "floor",
        "flower",
        "flowers",
        "fork",
        "fridge",
        "front",
        "glass",
        "glasses",
        "ground",
        "hallway",
        "image",
        "instructions",
        "items",
        "keyboard",
        "keys",
        "kitchen",
        "knife",
        "label",
        "laptop",
        "light",
        "living",
        "locked",
        "many",
        "menu",
        "microwave",
        "mirror",
        "moving",
        "much",
        "mug",
        "objects",
        "office",
        "open",
        "place",
        "oven",
        "package",
        "panel",
        "person",
        "phone",
        "photo",
        "picture",
        "plant",
        "plate",
        "platform",
        "promenade",
        "puddle",
        "read",
        "receive",
        "receipt",
        "refrigerator",
        "remote",
        "room",
        "rooms",
        "shelf",
        "shelves",
        "shower",
        "sign",
        "signs",
        "signal",
        "sink",
        "sitting",
        "sofa",
        "space",
        "spoon",
        "stairs",
        "staircase",
        "standing",
        "station",
        "stove",
        "street",
        "study",
        "switch",
        "table",
        "television",
        "temperature",
        "thermostat",
        "things",
        "time",
        "toilet",
        "traffic",
        "trains",
        "turn",
        "tv",
        "under",
        "umbrella",
        "vase",
        "visible",
        "vision",
        "wait",
        "wake",
        "walking",
        "wall",
        "wallet",
        "watching",
        "waving",
        "well",
        "where",
        "what",
        "window",
        "object",
        "location",
        "surroundings",
        "view",
        "area",
    }
)

# Explicit phrase fixes for common mishearings around hotwords. Longer phrases
# are applied first. Each replacement is kept only if parsing succeeds.
PHRASE_FIXES: tuple[tuple[str, str], ...] = (
    ("in front on me", "in front of me"),
    ("in front a me", "in front of me"),
    ("in front me", "in front of me"),
    ("in front on", "in front of"),
    ("in front a", "in front of"),
    ("wake it up", "wake up"),
    ("weak up", "wake up"),
    ("time on the", "turn on the"),
    ("be high me", "behind me"),
    ("be hide me", "behind me"),
    # "Can you describe ..." misheard as "K described ..." / "Okay, K described ...".
    ("okay described", "describe"),
    ("kay described", "describe"),
    ("k described", "describe"),
    ("k describe", "describe"),
    ("what is it for me", "what is in front of me"),
    ("what are texts", "what are these"),
    ("what are jacks", "what are those"),
    ("what on the", "what is on the"),
    ("what are the table", "what is on the table"),
    ("what are the desk", "what is on the desk"),
    ("what are the chair", "what is on the chair"),
    ("what are the shelf", "what is on the shelf"),
    ("what are the floor", "what is on the floor"),
    ("what are the counter", "what is on the counter"),
    ("what are the wall", "what is on the wall"),
    ("what are the fridge", "what is on the fridge"),
    ("what are the bed", "what is on the bed"),
    ("what are the sofa", "what is on the sofa"),
    ("what are the countertop", "what is on the countertop"),
    # Count follow-ups: ASR drops "how" ("Many cups.") or clips "Can you"
    # ("See the cups now."). "Can't how many?" is a mangled bare "How many?".
    ("can't how many", "how many"),
    ("cant how many", "how many"),
    ("can how many", "how many"),
    # Seen / object-list confusions.
    ("what are dose", "what are those"),
    ("what are dese", "what are these"),
    ("what are this", "what are these"),
    ("what is these", "what are these"),
    ("what is those", "what are those"),
    ("what are them", "what are those"),
    ("what are i in", "what are in"),
    ("distilled objects", "visible objects"),
    ("world and what", "what"),
    # Common "sea/see" and "in front" mishearings.
    ("do you sea", "do you see"),
    ("can you sea", "can you see"),
    ("in front for me", "in front of me"),
    ("in front for", "in front of"),
    ("what is this buck", "what is this book"),
)

LEADING_FILLERS = frozenset(
    {
        "uh",
        "uhm",
        "um",
        "hmm",
        "hm",
        "er",
        "ah",
        "like",
        "so",
        "and",
        "but",
        "oh",
        "ok",
        "okay",
        "k",
        "kay",
        "wait",
        "well",
        "actually",
    }
)
TRAILING_FILLERS = (" please", " thanks", " thank you")

_PROTECTED = object_words() | frozenset(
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
        "tell",
        "show",
        "name",
        "list",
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
        "wake",
        "wakeup",
        "hey",
        "hi",
        "hello",
        "yes",
        "no",
        # Domain question/room words: protect a correctly spelled word from a
        # one-edit "repair" (e.g. place -> plate).
        "place",
        "places",
        "room",
        "rooms",
        "area",
        "space",
        "location",
        "environment",
        "surroundings",
        "view",
        "inside",
        "outside",
        "around",
        "kind",
        "type",
        "sort",
        "object",
        "objects",
        "thing",
        "things",
        "item",
        "items",
        "visible",
        "picture",
        "image",
        "photo",
        "camera",
        "wait",
        "well",
    }
)


@dataclass(frozen=True)
class HotwordResult:
    text: str
    fixes: tuple[tuple[str, str], ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.fixes)


def repair_hotwords(
    text: str, max_words: int = MAX_REPAIR_WORDS
) -> HotwordResult:
    original = (text or "").strip()
    if not original:
        return HotwordResult(text or "")
    tokens = WORD.findall(original)
    if len(tokens) > max_words:
        # Background conversation: never shorten it into a command.
        return HotwordResult(original)

    # 1. Phrase-level fixes and one-edit domain-word repair. Keep them only
    # when the result still parses (this also catches "lable" -> "label" when
    # the typo had accidentally parsed as a generic DESCRIBE).
    fixed, fixes = _apply_phrase_fixes(original)
    combined, token_fixes = _repair_tokens(fixed)
    all_fixes = list(fixes) + list(token_fixes)
    cleaned = _strip_fillers(combined)
    if cleaned and parse(cleaned).intent is not Intent.UNKNOWN:
        if cleaned != combined:
            all_fixes.append((combined, cleaned))
        if cleaned != original:
            return HotwordResult(cleaned, tuple(all_fixes))
        return HotwordResult(original)

    if _recognised(original):
        return HotwordResult(original)

    # 2. Extract a recognised command clause from a short noisy transcript.
    extracted = _extract_command_clause(original)
    if extracted is not None:
        return HotwordResult(
            extracted,
            ((original, extracted),),
        )
    # 3. No punctuation/extra lead-in words: scan short token windows for a
    # recognised command phrase ("World and what objects are on this table?").
    words = original.split()
    best_span: tuple[int, int] | None = None
    for start in range(len(words)):
        for end in range(len(words), start + 2, -1):
            if best_span is not None and (end - start) <= (best_span[1] - best_span[0]):
                break
            candidate = " ".join(words[start:end]).strip(" .,!?;:")
            if len(WORD.findall(candidate)) < 3:
                continue
            if parse(candidate).intent is not Intent.UNKNOWN:
                best_span = (start, end)
                break
    if best_span is not None:
        extracted = " ".join(words[best_span[0] : best_span[1]]).strip(" .,!?;:")
        if extracted and extracted != original:
            return HotwordResult(extracted, ((original, extracted),))
    return HotwordResult(original)


def _recognised(text: str) -> bool:
    cleaned = _strip_fillers(text)
    return bool(cleaned) and parse(cleaned).intent is not Intent.UNKNOWN


def _strip_fillers(text: str) -> str:
    cleaned = " ".join((text or "").strip().split())
    lowered = cleaned.lower()
    for tail in TRAILING_FILLERS:
        if lowered.endswith(tail):
            cleaned = cleaned[: -len(tail)].strip()
            lowered = cleaned.lower()
    while True:
        words = cleaned.split()
        if len(words) <= 1 or words[0].lower().strip(",.!?") not in LEADING_FILLERS:
            break
        cleaned = " ".join(words[1:])
    return cleaned.strip(" ,;:-")


def _apply_phrase_fixes(text: str) -> tuple[str, list[tuple[str, str]]]:
    fixed = text
    fixes: list[tuple[str, str]] = []
    for heard, replacement in PHRASE_FIXES:
        if heard == replacement:
            continue
        pattern = re.compile(rf"\b{re.escape(heard)}\b", re.IGNORECASE)
        if pattern.search(fixed) is None:
            continue
        fixed = pattern.sub(replacement, fixed)
        fixes.append((heard, replacement))
    # "whats behind me" -> "what's behind me" (not "what is behind me").
    apostrophe = re.compile(r"\bwhats\b", re.IGNORECASE)
    if apostrophe.search(fixed) is not None:
        fixed = apostrophe.sub("what's", fixed)
        fixes.append(("whats", "what's"))
    # Dropped "how": "Many cups." -> "how many cups." Only kept when the
    # rewrite actually parses as COUNT (the caller re-validates as well).
    if re.match(r"^many\s+\w+", fixed, re.IGNORECASE):
        candidate = re.sub(
            r"^many\b", "how many", fixed, count=1, flags=re.IGNORECASE
        )
        if parse(candidate).intent is Intent.COUNT:
            fixed = candidate
            fixes.append(("many ...", "how many ..."))
    # Clipped "Can you": "See the cups now." -> "can you see the cups now."
    if re.match(r"^see\s+", fixed, re.IGNORECASE) and parse(fixed).intent is Intent.UNKNOWN:
        candidate = "can you " + fixed[:1].lower() + fixed[1:]
        if parse(candidate).intent is not Intent.UNKNOWN:
            fixed = candidate
            fixes.append(("see ...", "can you see ..."))
    # Clipped "Do you": "You see the cups?" -> "do you see the cups?"
    if re.match(r"^you\s+see\s+", fixed, re.IGNORECASE) and parse(fixed).intent is Intent.UNKNOWN:
        candidate = "do " + fixed[:1].lower() + fixed[1:]
        if parse(candidate).intent is not Intent.UNKNOWN:
            fixed = candidate
            fixes.append(("you see ...", "do you see ..."))
    # Dropped leading "w": "hat is in front of me?" -> "what is in front of me?"
    if re.match(r"^hat\s+(?:is|are)\b", fixed, re.IGNORECASE) and parse(fixed).intent is Intent.UNKNOWN:
        candidate = "w" + fixed
        if parse(candidate).intent is not Intent.UNKNOWN:
            fixed = candidate
            fixes.append(("hat is ...", "what is ..."))
    return " ".join(fixed.split()), fixes


def _repair_tokens(text: str) -> tuple[str, list[tuple[str, str]]]:
    fixes: list[tuple[str, str]] = []

    def replace(match: re.Match[str]) -> str:
        heard = match.group(0)
        word = heard.lower()
        if len(word) < 4 or word in _PROTECTED or word in HOTWORDS:
            return heard
        best: tuple[tuple[int, int, int, str], str] | None = None
        for candidate in HOTWORDS:
            if abs(len(candidate) - len(word)) > 1:
                continue
            # Never change singular<->plural just by one trailing "s": ASR
            # "where are the exits" must stay plural, not become "exit".
            if (
                word.endswith("s")
                and candidate == word[:-1]
                or candidate.endswith("s")
                and word == candidate[:-1]
            ):
                continue
            distance = _distance(word, candidate)
            if distance > 1:
                continue
            # Deterministic tie-break: same first letter then closest length,
            # so "lable" prefers "label" over "table" (both distance 1).
            rank = (
                distance,
                0 if candidate[:1] == word[:1] else 1,
                abs(len(candidate) - len(word)),
                candidate,
            )
            if best is None or rank < best[0]:
                best = (rank, candidate)
        if best is None:
            return heard
        fixed = best[1]
        fixes.append((heard, fixed))
        return _match_case(heard, fixed)

    repaired = WORD.sub(replace, text)
    return " ".join(repaired.split()), fixes


def _extract_command_clause(text: str) -> str | None:
    """Pick a recognised clause from a short multi-clause noisy transcript."""
    clauses = [
        part.strip()
        for part in re.split(r"(?<=[.!?;])\s+|\n+", text)
        if part.strip()
    ]
    if len(clauses) <= 1:
        return None
    candidates: list[str] = []
    seen: set[str] = set()
    for clause in clauses:
        cleaned = _strip_fillers(clause).strip(" .,!?;")
        if not cleaned:
            continue
        if len(WORD.findall(cleaned)) < 2:
            continue
        if parse(cleaned).intent is Intent.UNKNOWN:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        candidates.append(cleaned)
    if not candidates:
        return None
    # Prefer the longest recognised clause (ties go to the later one, which is
    # usually the actual command after an ASR false start).
    best = max(enumerate(candidates), key=lambda item: (len(item[1].split()), item[0]))
    return best[1]


def _match_case(heard: str, fixed: str) -> str:
    if heard.isupper() and len(heard) > 1:
        return fixed.upper()
    if heard[:1].isupper():
        return fixed[:1].upper() + fixed[1:]
    return fixed


def _distance(first: str, second: str) -> int:
    """Optimal-string-alignment distance (Levenshtein + adjacent swap)."""
    rows = len(first) + 1
    cols = len(second) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i
    for j in range(cols):
        table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if first[i - 1] == second[j - 1] else 1
            table[i][j] = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + cost,
            )
            if (
                i > 1
                and j > 1
                and first[i - 1] == second[j - 2]
                and first[i - 2] == second[j - 1]
            ):
                table[i][j] = min(table[i][j], table[i - 2][j - 2] + 1)
    return table[-1][-1]
