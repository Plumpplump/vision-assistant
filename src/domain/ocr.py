# Author: David Li, SISHK

"""OCR text handling: floor labels, labels, signs, prices and dates.

PP-OCRv6-small (through ``adapters.ocr``) returns text lines such as "12/F",
"Level 3", "EXIT A", "New Jade Gardens", "$24.50" or "BEST BEFORE 12/2027".
This module is pure Python: it cleans the lines, parses structured fields,
and turns OCR text into a short spoken answer. It never runs OCR itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PATTERNS = (
    # 12/F, 12 / F
    (re.compile(r"\b(\d{1,3})\s*/\s*f\b", re.IGNORECASE), 1, 1),
    # Level 3, Floor 12, L3
    (re.compile(r"\b(?:level|floor|lvl|l)\s*(\d{1,3})\b", re.IGNORECASE), 1, 1),
    # 12th floor
    (
        re.compile(r"\b(\d{1,3})\s*(?:st|nd|rd|th)\s*floor\b", re.IGNORECASE),
        1,
        1,
    ),
    # 12樓 / 12楼
    (re.compile(r"(\d{1,3})\s*[樓楼]"), 1, 1),
    # Basement 2, B1
    (re.compile(r"\b(?:basement|b)\s*(\d{1,2})\b", re.IGNORECASE), 1, -1),
    # 地庫2 / 地库2
    (re.compile(r"地[庫库]\s*(\d{1,2})"), 1, -1),
)

GROUND_PATTERNS = (
    re.compile(r"\b(?:g|gf|ground)\s*(?:floor)?\b", re.IGNORECASE),
    re.compile(r"地下"),
)
LOWER_GROUND = re.compile(r"\b(?:lg|lower\s+ground)\b", re.IGNORECASE)
UPPER_GROUND = re.compile(r"\b(?:ug|upper\s+ground)\b", re.IGNORECASE)

# --------------------------------------------------------------- general OCR

DATE_RE = re.compile(
    r"\b(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{2,4}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}"
    r")\b",
    re.IGNORECASE,
)
EXPIRY_CUE = re.compile(
    r"\b(?:best\s+before|use\s+by|best\s+by|exp(?:iry|ires|iration)?(?:\s+date)?|bbd?)\b",
    re.IGNORECASE,
)
PRICE_RE = re.compile(
    r"(?:HK\$|HKD|US\$|USD|\$|€|£)\s*\d{1,5}(?:[.,]\d{1,2})?"
    r"|\b\d{1,5}\.\d{2}\b",
    re.IGNORECASE,
)
ROUTE_RE = re.compile(r"\b(?:[A-Z]{1,2}\s?\d{1,3}[A-Z]?|\d{1,3}[A-Z])\b")
NUMBER_ROUTE_RE = re.compile(r"\b([1-9]\d{0,2}[A-Z]?)\b")
TEMPERATURE_RE = re.compile(
    r"(-?\d{1,3}(?:\.\d)?)\s*(?:°\s*[CF]?|℃|℉|degrees?\s*[CF]?)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TextLine:
    text: str
    confidence: float = 1.0


@dataclass(frozen=True)
class FloorReading:
    floor: int
    text: str
    confidence: float = 1.0


def parse_floor_text(text: str) -> int | None:
    """Return an absolute floor number, or None when the text is not a floor."""
    if not text:
        return None
    cleaned = " ".join(str(text).replace("—", "-").split())
    if LOWER_GROUND.search(cleaned):
        return -1
    if UPPER_GROUND.search(cleaned):
        return 0
    if any(pattern.search(cleaned) for pattern in GROUND_PATTERNS):
        return 0
    for pattern, group, sign in PATTERNS:
        match = pattern.search(cleaned)
        if match is None:
            continue
        try:
            value = int(match.group(group))
        except (IndexError, ValueError):
            continue
        floor = value * sign
        if -20 <= floor <= 200:
            return floor
    return None


def floor_from_lines(lines: list[TextLine]) -> FloorReading | None:
    """Pick the most confident floor-labelled line."""
    best: FloorReading | None = None
    for line in lines:
        floor = parse_floor_text(line.text)
        if floor is None:
            continue
        reading = FloorReading(floor=floor, text=line.text, confidence=line.confidence)
        if best is None or reading.confidence > best.confidence:
            best = reading
    return best


def readable_lines(
    lines: list[TextLine],
    min_confidence: float = 0.45,
    max_lines: int = 8,
) -> list[str]:
    """Clean, deduplicate and order OCR lines for display/speech."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for line in lines:
        text = " ".join(str(line.text or "").replace("\n", " ").split())
        if not text or line.confidence < min_confidence:
            continue
        core = text.strip(".,;:-")
        if not core:
            continue
        # Keep a single capital letter or digit (MTR exit "A", platform "2")
        # only when recognition is confident; drop other one-char noise.
        if len(core) < 2 and not (
            core.isalnum() and core.isupper() and line.confidence >= 0.8
        ):
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
        if len(cleaned) >= max_lines:
            break
    return cleaned


def join_text(lines: list[TextLine], **kwargs) -> str:
    return " ".join(readable_lines(lines, **kwargs))


def truncate_words(text: str, max_words: int = 16) -> str:
    words = (text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(",;:") + "…"


def parse_expiry_text(text: str) -> str | None:
    if not text:
        return None
    cue = EXPIRY_CUE.search(text)
    if cue:
        rest = text[cue.end() :].strip(" :,-")
        date = DATE_RE.search(rest[:24]) or DATE_RE.search(text)
        if date:
            return " ".join(
                (cue.group(0) + " " + date.group(0)).split()
            )
        token = rest.split()[0] if rest.split() else ""
        if token and any(ch.isdigit() for ch in token):
            return f"{cue.group(0)} {token}"
    date = DATE_RE.search(text)
    return date.group(0) if date else None


def parse_price_text(text: str) -> str | None:
    if not text:
        return None
    match = PRICE_RE.search(text)
    if not match:
        return None
    value = match.group(0).strip()
    value = re.sub(r"(?i)hkd", "HK$", value)
    value = value.replace(" ", "")
    return value


def parse_bus_routes(text: str) -> list[str]:
    if not text:
        return []
    cleaned = PRICE_RE.sub(" ", DATE_RE.sub(" ", text))
    matches: list[tuple[int, str]] = []
    for match in ROUTE_RE.finditer(cleaned):
        token = re.sub(r"\s+", "", match.group(0)).upper()
        if 1 <= len(token) <= 5 and not token.isalpha():
            matches.append((match.start(), token))
    for match in NUMBER_ROUTE_RE.finditer(cleaned):
        token = match.group(1)
        if len(token) == 4 and token[:2] in {"19", "20"}:
            continue
        matches.append((match.start(), token))
    routes: list[str] = []
    for _position, token in sorted(matches):
        if token not in routes:
            routes.append(token)
    return routes[:6]


def parse_temperature_text(text: str) -> str | None:
    if not text:
        return None
    match = TEMPERATURE_RE.search(text)
    if not match:
        return None
    return match.group(0).strip()


def answer_read_question(
    question: str,
    lines: list[TextLine],
    category: str | None = None,
) -> str:
    """Turn OCR lines into one concise spoken answer; empty when no text."""
    text = join_text(lines)
    if not text:
        return ""
    lowered = (question or "").lower()
    kind = (category or "").lower()

    if kind == "expiry" or any(
        word in lowered
        for word in ("expire", "expiry", "expiration", "best before", "use by")
    ):
        expiry = parse_expiry_text(text)
        if expiry:
            return f"It says: {expiry}. Check the date carefully."
        return f"I read: {truncate_words(text)}."

    if kind in {"price", "receipt"} or any(
        word in lowered
        for word in ("how much", "price", "cost", "receipt", "total")
    ):
        price = parse_price_text(text)
        if price:
            return f"It shows {price}."
        return f"I read: {truncate_words(text)}."

    if kind == "route" or any(
        phrase in lowered
        for phrase in ("bus route", "bus number", "what number is this bus", "which bus")
    ):
        routes = parse_bus_routes(text)
        if routes:
            return f"It shows route {', '.join(routes)}."
        return f"I read: {truncate_words(text)}."

    if kind in {"screen", "appliance"}:
        temperature = parse_temperature_text(text)
        if temperature:
            return f"The display reads {temperature}."
        return f"The display reads: {truncate_words(text, 14)}."

    cleaned = truncate_words(text, 18).rstrip(" .,;:")
    if kind == "address":
        return f"I read: {cleaned}."
    if kind == "instructions":
        return f"It says: {cleaned}."
    return f"I read: {cleaned}."
