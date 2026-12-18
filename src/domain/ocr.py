# Author: David Li, SISHK

"""Floor labels from OCR text.

PP-OCR (or any text reader) returns lines such as "12/F", "Level 3", "G" or
"B1". This module turns those into an absolute floor number. It does not run
the OCR itself; that adapter lives in ``adapters/ocr``.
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
