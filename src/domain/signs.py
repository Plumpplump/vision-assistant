# Author: David Li, SISHK

"""Sign and place reasoning: turn text/shape evidence into a short answer.

The models supply two different things and neither is trustworthy alone:

* the OpenCV sign detector says "there is a green exit-shaped panel here";
* MobileCLIP2 says "this crop looks like a bus stop sign";
* the VLM reads "EXIT B 第一街 First Street" from the crop.

:func:`parse_sign_text` normalises all of that into :class:`SignReading`, and
the ``answer_*`` functions produce a single, short spoken sentence. Keep the
answers under ~18 words: this is audio for someone walking, not a caption.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from .lexicon import (
    BUS_STOP_WORDS,
    DIRECTION_WORDS,
    ENTRANCE_WORDS,
    EXIT_WORDS,
    MTR_WORDS,
    SIGN_SPEECH,
)

MAX_TEXT_WORDS = 16
MAX_DESTINATION_WORDS = 6


class SignKind(str, Enum):
    EXIT = "exit"
    ENTRANCE = "entrance"
    DIRECTION = "direction"
    BUS_STOP = "bus_stop"
    STREET = "street"
    SHOP = "shop"
    TOILET = "toilet"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class SignReading:
    """What one sign appears to be and what it says."""

    kind: SignKind = SignKind.UNKNOWN
    text: str = ""
    exit_code: str | None = None
    destination: str | None = None
    direction: str | None = None
    station: str | None = None
    platform: str | None = None
    route: str | None = None
    # True only when the candidate came from the tall-pole heuristic. Hong Kong
    # bus stops are told apart from other shelters by the sign pole.
    has_pole: bool = False
    # Set when a model explicitly says it cannot see/read a sign. Callers must
    # not turn that into a positive answer.
    visible: bool = True
    # Best MobileCLIP2 score for this sign kind (None when CLIP was unavailable).
    clip_support: float | None = None
    confidence: float = 0.0

    @property
    def label(self) -> str:
        return SIGN_SPEECH.get(self.kind.value, "sign")

    @property
    def found(self) -> bool:
        return self.kind is not SignKind.UNKNOWN


EXIT_CODE_RE = re.compile(r"\b(?:exit\s+|出口\s*)([a-z])\b", re.IGNORECASE)
BARE_LETTER_RE = re.compile(r"\b([A-Z])\b")
STATION_RE = re.compile(r"([A-Z][A-Za-z'’ .-]{1,40}?)\s+Station\b")
PLATFORM_RE = re.compile(r"\bplatform\s*(\d+[A-Za-z]?)", re.IGNORECASE)
ROUTE_RE = re.compile(r"\b([A-Z]{1,2}\d{1,3}[A-Z]?|\d{1,3}[A-Z]?)\b")
TO_RE = re.compile(r"\b(?:to|towards?|toward)\s+(.+)$", re.IGNORECASE)

DIRECTION_WORDS_MAP = (
    ("straight ahead", "ahead"),
    ("straight", "ahead"),
    ("upstairs", "up"),
    ("downstairs", "down"),
    ("left", "left"),
    ("right", "right"),
    ("ahead", "ahead"),
    ("forward", "ahead"),
    ("up", "up"),
    ("down", "down"),
)

NEGATIVE_PHRASES = (
    "not clearly visible",
    "not visible",
    "no sign",
    "not a sign",
    "cannot see",
    "can't see",
    "could not see",
    "couldn't see",
    "unable to read",
    "cannot read",
    "can't read",
    "no readable",
)

ARROWS = {
    "←": "left",
    "→": "right",
    "↑": "ahead",
    "↓": "down",
    "↖": "left",
    "↗": "right",
    "↘": "right",
    "↙": "left",
}


def parse_sign_text(raw: str, hint: SignKind | None = None) -> SignReading:
    """Parse a VLM/OCR reading into a typed sign description."""
    text = _clean_text(raw)
    lowered = text.lower()
    if not text:
        return SignReading(kind=hint or SignKind.UNKNOWN)

    kind = _kind(lowered, hint)
    exit_code = _exit_code(text)
    destination = _destination(text, exit_code)
    direction = _direction(lowered, text)
    station = _station(text)
    platform = _platform(text)
    route = _route(text) if kind is SignKind.BUS_STOP else None

    if _negative(lowered) and not any(
        (exit_code, destination, direction, station, platform, route)
    ):
        return SignReading(
            kind=SignKind.UNKNOWN,
            text=text,
            visible=False,
            confidence=0.1,
        )

    confidence = 0.35
    confidence += 0.25 if kind is not SignKind.UNKNOWN else 0.0
    confidence += 0.15 if exit_code else 0.0
    confidence += 0.10 if destination else 0.0
    confidence += 0.08 if direction else 0.0
    confidence += 0.05 if station or platform or route else 0.0
    return SignReading(
        kind=kind,
        text=text,
        exit_code=exit_code,
        destination=destination,
        direction=direction,
        station=station,
        platform=platform,
        route=route,
        confidence=min(0.98, confidence),
    )


def read_prompt(kind: SignKind | None = None) -> str:
    """One short VLM instruction; sign text is the only thing wanted."""
    if kind is SignKind.EXIT:
        return (
            "Read this MTR exit sign. Reply with the exit letter and the "
            "English place name only. If the words are not clearly visible, "
            "reply: not clearly visible."
        )
    if kind is SignKind.BUS_STOP:
        return (
            "Read this bus stop sign. Reply with the English stop name and "
            "route numbers only. If the words are not clearly visible, reply: "
            "not clearly visible."
        )
    if kind is SignKind.DIRECTION:
        return (
            "Read the largest words on this sign and any arrow direction. "
            "Reply in one short line with the words and direction only. If "
            "the words are not clearly visible, reply: not clearly visible."
        )
    return (
        "Read the words on this sign. Reply with the words only, in one short "
        "line. If the words are not clearly visible, reply: not clearly visible."
    )


# ------------------------------------------------------------------- parsing


def _negative(lowered: str) -> bool:
    return any(phrase in lowered for phrase in NEGATIVE_PHRASES)


def _kind(lowered: str, hint: SignKind | None) -> SignKind:
    if any(word in lowered for word in EXIT_WORDS):
        return SignKind.EXIT
    if any(word in lowered for word in BUS_STOP_WORDS):
        return SignKind.BUS_STOP
    if any(word in lowered for word in ENTRANCE_WORDS):
        return SignKind.ENTRANCE
    if any(word in lowered for word in DIRECTION_WORDS) or any(
        arrow in lowered for arrow in ARROWS
    ):
        return SignKind.DIRECTION
    if any(word in lowered for word in MTR_WORDS) and "exit" not in lowered:
        if "train" in lowered and "station" not in lowered:
            return SignKind.DIRECTION
        return SignKind.ENTRANCE
    if "toilet" in lowered or "washroom" in lowered or "restroom" in lowered:
        return SignKind.TOILET
    if "street" in lowered or "road" in lowered or "lane" in lowered:
        return SignKind.STREET
    if any(word in lowered for word in ("shop", "restaurant", "open", "sale")):
        return SignKind.SHOP
    return hint or SignKind.UNKNOWN


def _exit_code(text: str) -> str | None:
    match = EXIT_CODE_RE.search(text)
    if match:
        return match.group(1).upper()
    stripped = text.strip(" .:-")
    if "exit" in stripped.lower() and len(stripped) <= 3:
        letter = BARE_LETTER_RE.search(stripped)
        if letter:
            return letter.group(1)
    # OCR often returns the big exit letter before the word EXIT, e.g.
    # "出 A 新翠花園 EXIT New Jade Gardens". Accept one standalone capital
    # letter only on exit-looking text, never in ordinary prose ("exits").
    if "exit" in stripped.lower() or "出口" in stripped:
        standalone = re.search(r"(?<![A-Za-z0-9])([A-H](?:\d)?)(?![A-Za-z0-9])", stripped)
        if standalone:
            return standalone.group(1)
        standalone = re.search(r"(?<![A-Za-z0-9])([K-Z](?:\d)?)(?![A-Za-z0-9])", stripped)
        if standalone:
            return standalone.group(1)
    return None


def _destination(text: str, exit_code: str | None) -> str | None:
    if exit_code:
        match = EXIT_CODE_RE.search(text)
        if match:
            rest = text[match.end() :].strip(" :,-–—|")
            rest = _strip_direction_prefix(rest)
            latin = _prefer_latin(rest)
            if latin:
                return _limit_words(latin, MAX_DESTINATION_WORDS)
        lowered = text.lower()
        if "exit" in lowered:
            index = lowered.rfind("exit")
            for part in (text[index + 4 :], text[:index]):
                cleaned = _strip_direction_prefix(
                    part.strip(" :,-–—|")
                )
                # Drop a trailing standalone exit letter from the prefix half.
                cleaned = re.sub(
                    r"(?<![A-Za-z0-9])[A-Z](?:\d)?(?![A-Za-z0-9])",
                    " ",
                    cleaned,
                    count=1,
                )
                latin = _prefer_latin(cleaned)
                if latin:
                    return _limit_words(latin, MAX_DESTINATION_WORDS)
    match = TO_RE.search(text)
    if match:
        candidate = _strip_direction_prefix(match.group(1))
        if candidate and candidate.lower() not in {"the trains", "trains", "exit"}:
            latin = _prefer_latin(candidate)
            if latin:
                return _limit_words(latin, MAX_DESTINATION_WORDS)
    return None


def _prefer_latin(text: str) -> str:
    """A bilingual HK sign usually repeats the name in English.

    The TTS voice is English-only, so prefer the Latin half when present.
    """
    match = re.search(r"[A-Za-z0-9][A-Za-z0-9'’ .-]{2,60}", text)
    if match:
        latin = match.group(0).strip(" .,-")
        if len(latin) >= 3:
            return latin
    return ""


def _strip_direction_prefix(text: str) -> str:
    cleaned = text.strip(" :,-–—|")
    for prefix in ("towards ", "toward ", "to "):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    return cleaned


def _direction(lowered: str, text: str) -> str | None:
    for arrow, direction in ARROWS.items():
        if arrow in text:
            return direction
    for word, direction in DIRECTION_WORDS_MAP:
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            return direction
    return None


def _station(text: str) -> str | None:
    match = STATION_RE.search(text)
    if not match:
        return None
    name = match.group(1).strip(" .,-")
    name = re.sub(
        r"^(?:this is|welcome to|you are at|at|the)\s+",
        "",
        name,
        flags=re.IGNORECASE,
    ).strip(" .,-")
    if not name or name.upper() in {"MTR", "THE", "THIS", "A"}:
        return None
    return _limit_words(name, 5)


def _platform(text: str) -> str | None:
    match = PLATFORM_RE.search(text)
    return match.group(1).upper() if match else None


def _route(text: str) -> str | None:
    match = ROUTE_RE.search(text)
    return match.group(1) if match else None


def _clean_text(text: str) -> str:
    cleaned = " ".join((text or "").replace("\n", " ").split())
    if len(cleaned.split()) > 24:
        cleaned = " ".join(cleaned.split()[:24])
    return cleaned.strip(" .")


def _limit_words(text: str, limit: int) -> str:
    words = text.split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit])


# ------------------------------------------------------------------- answers


def answer_sign(
    reading: SignReading,
    question: str = "",
    position: str = "ahead",
    wanted_exit: str | None = None,
) -> str:
    """One concise answer for a sign question."""
    lowered = question.lower()
    where = relative(position)

    if wanted_exit and reading.exit_code and reading.exit_code.upper() != wanted_exit.upper():
        return (
            f"I see Exit {reading.exit_code}, {where}, but not Exit "
            f"{wanted_exit.upper()}."
        )
    if wanted_exit and not reading.found:
        return answer_no_sign("exit")
    if wanted_exit and reading.found and not reading.exit_code:
        if reading.kind is SignKind.EXIT:
            return (
                f"I see an exit sign {where}, but I can't read the exit letter."
            )
        if reading.kind is SignKind.ENTRANCE:
            return f"I see an MTR entrance {where}, not an exit sign."
        return answer_no_sign("exit")

    if not reading.found:
        if reading.text and _has_latin(reading.text):
            return f"The sign says: {_limit_words(reading.text, MAX_TEXT_WORDS)}."
        if reading.text:
            return "I can't read the English text on this sign."
        return answer_no_sign("sign")
    if (
        "exit" in lowered
        and "bus" not in lowered
        and reading.kind not in {SignKind.EXIT, SignKind.ENTRANCE, SignKind.DIRECTION}
    ):
        return answer_no_sign("exit")
    if "entrance" in lowered and reading.kind is SignKind.EXIT:
        return f"I see an exit sign {where}, not the entrance."

    if any(word in lowered for word in ("what does", "read", "written", "say")):
        return _read_answer(reading, wanted_exit)
    if "which direction" in lowered or "which way" in lowered or "direction is" in lowered:
        return _direction_answer(reading, where, wanted_exit)
    if "type" in lowered or "kind" in lowered or "sort" in lowered:
        return _type_answer(reading)
    if "where" in lowered or "which exit" in lowered:
        return _where_answer(reading, where, wanted_exit)
    if lowered.startswith(("is this", "is there", "do you see", "can you see")):
        return _type_answer(reading)
    return _type_answer(reading)


def _type_answer(reading: SignReading) -> str:
    if reading.kind is SignKind.BUS_STOP and not reading.has_pole:
        return (
            "This looks like a bus stop, but I can't see the sign pole clearly."
        )
    label = reading.label
    article = _article(label)
    sentence = f"This is {article} {label}."
    extra = _detail_suffix(reading)
    return sentence + (f" {extra}" if extra else "")


def _article(label: str) -> str:
    lowered = label.lower()
    if lowered.startswith("mtr") or lowered[:1] in "aeiou":
        return "an"
    return "a"


def _read_answer(reading: SignReading, wanted_exit: str | None = None) -> str:
    if reading.kind is SignKind.BUS_STOP:
        if reading.route:
            return f"It says stop {reading.route}."
        if _has_latin(reading.text):
            return f"It says: {_limit_words(reading.text, MAX_TEXT_WORDS)}."
        return "This is a bus stop sign. I can't read the English text."
    code = wanted_exit or reading.exit_code
    if code and reading.destination:
        return f"It says Exit {code}, toward {reading.destination}."
    if code:
        return f"It says Exit {code}."
    if reading.platform:
        return f"It says Platform {reading.platform}."
    if reading.destination:
        return f"It says {reading.destination}."
    if reading.route:
        return f"It says bus stop {reading.route}."
    if reading.text:
        if _has_latin(reading.text):
            latin = _prefer_latin(reading.text) or reading.text
            return f"It says: {_limit_words(latin, MAX_TEXT_WORDS)}."
        return "I can't read the English text on this sign."
    return "I can't read the text clearly. Move closer and face the sign."


def _has_latin(text: str) -> bool:
    return re.search(r"[A-Za-z]{2,}", text or "") is not None


def _direction_answer(
    reading: SignReading, where: str, wanted_exit: str | None = None
) -> str:
    code = wanted_exit or reading.exit_code
    if reading.kind is SignKind.EXIT:
        if reading.direction:
            suffix = f", toward {reading.destination}" if reading.destination else ""
            subject = f"Exit {code}" if code else "The exit"
            return f"{subject} is to the {reading.direction}{suffix}."
        subject = f"Exit {code} sign" if code else "The exit sign"
        return f"{subject} is {where}."
    if reading.direction:
        suffix = f" toward {reading.destination}" if reading.destination else ""
        return f"This sign points {reading.direction}{suffix}."
    return f"The {reading.label} is {where}."


def _where_answer(
    reading: SignReading, where: str, wanted_exit: str | None = None
) -> str:
    code = wanted_exit or reading.exit_code
    if reading.kind is SignKind.EXIT:
        suffix = f", toward {reading.destination}" if reading.destination else ""
        if code:
            return f"Exit {code} is {where}{suffix}."
        return f"I see an exit sign {where}{suffix}."
    if reading.kind is SignKind.ENTRANCE:
        station = f" for {reading.station} Station" if reading.station else ""
        return f"I see an MTR entrance {where}{station}."
    if reading.kind is SignKind.BUS_STOP:
        route = f", stop {reading.route}" if reading.route else ""
        return f"I see a bus stop sign {where}{route}."
    if reading.kind is SignKind.DIRECTION:
        extra = f", pointing {reading.direction}" if reading.direction else ""
        return f"I see a direction sign {where}{extra}."
    return f"I see a {reading.label} {where}."


def _detail_suffix(reading: SignReading) -> str:
    if reading.kind is SignKind.EXIT and reading.exit_code:
        if reading.destination:
            return f"Exit {reading.exit_code}, toward {reading.destination}."
        return f"Exit {reading.exit_code}."
    if reading.kind is SignKind.ENTRANCE and reading.station:
        return f"{reading.station} Station."
    if reading.kind is SignKind.BUS_STOP and reading.route:
        return f"Stop {reading.route}."
    if reading.direction and reading.kind is SignKind.DIRECTION:
        return f"It points {reading.direction}."
    return ""


def answer_place(
    wanted: str,
    reading: SignReading,
    question: str = "",
    position: str = "ahead",
) -> str:
    """Answer "is this a bus stop?" / "which station is this?"."""
    wanted_lower = (wanted or "").lower()
    where = relative(position)
    if "bus" in wanted_lower:
        if reading.kind is SignKind.BUS_STOP:
            if not reading.has_pole:
                return (
                    "This looks like a bus stop, but I can't see the sign "
                    "pole clearly."
                )
            route = f", stop {reading.route}" if reading.route else ""
            return f"Yes, this is a bus stop sign{route}, {where}."
        return answer_no_sign("bus stop")
    if "entrance" in wanted_lower:
        if reading.kind is SignKind.ENTRANCE:
            station = f", {reading.station} Station" if reading.station else ""
            return f"Yes, this is an MTR station entrance{station}, {where}."
        return answer_no_sign("MTR entrance")
    if "exit" in wanted_lower:
        return answer_sign(reading, question, position)
    if reading.kind in {SignKind.ENTRANCE, SignKind.EXIT, SignKind.DIRECTION}:
        station = f", {reading.station} Station" if reading.station else ""
        return f"Yes, this looks like an MTR station{station}."
    return answer_no_sign("MTR sign")


def answer_no_sign(wanted: str = "sign") -> str:
    wanted_lower = (wanted or "sign").lower()
    if "bus" in wanted_lower:
        return "I don't see a bus stop sign pole. Bus stops have a sign on a pole."
    if "exit" in wanted_lower:
        return "I can't see an exit sign. Look for green EXIT signs or ask staff."
    if "entrance" in wanted_lower:
        return "I don't see an MTR entrance. Look for the red MTR logo."
    if "mtr" in wanted_lower or "station" in wanted_lower:
        return "I don't see an MTR sign. Look for the red MTR logo."
    return "I don't see a sign. Move closer and point the camera at it."


def relative(position: str) -> str:
    return {
        "left": "on your left",
        "right": "on your right",
        "ahead": "ahead",
    }.get(position, "ahead")
