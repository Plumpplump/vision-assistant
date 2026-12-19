# Author: David Li, SISHK

"""Room vocabulary, aliases and zero-shot prompts.

The app answers room questions ("what is this place?", "what is inside?",
"is this a toilet?") with a local MobileCLIP2-S2 room check plus the reference
gallery for photographed examples (currently the Toilet references).  This
module holds the plain vocabulary and prompt policy; no models or I/O live
here so intent parsing and tests stay deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RoomSpec:
    kind: str
    label: str
    aliases: tuple[str, ...]
    prompts: tuple[str, ...]
    conflict_words: tuple[str, ...] = ()


ROOM_SPECS: dict[str, RoomSpec] = {
    "toilet": RoomSpec(
        kind="toilet",
        label="a toilet or bathroom",
        aliases=(
            "toilet",
            "toilets",
            "toilet room",
            "bathroom",
            "bathrooms",
            "washroom",
            "washrooms",
            "restroom",
            "restrooms",
            "lavatory",
            "lavatories",
            "loo",
            "loos",
            "powder room",
            "public toilet",
            "public bathroom",
            "men's room",
            "ladies room",
            "gents",
            "wc",
            "water closet",
        ),
        prompts=(
            "a photo of a toilet",
            "a bathroom with a toilet and sink",
            "a public toilet with cubicles and washbasins",
            "a tiled bathroom with a mirror and sink",
            "a restroom with a toilet bowl",
            "a toilet room with a toilet and hand basin",
        ),
        conflict_words=(
            "toilet",
            "bathroom",
            "washroom",
            "restroom",
            "lavatory",
            "loo",
        ),
    ),
    "kitchen": RoomSpec(
        kind="kitchen",
        label="a kitchen",
        aliases=(
            "kitchen",
            "kitchens",
            "kitchenette",
            "kitchen area",
            "cooking area",
        ),
        prompts=(
            "a photo of a kitchen",
            "a kitchen with cabinets, a stove and a refrigerator",
            "a kitchen counter with a sink, microwave and pots",
            "a modern kitchen with an oven and cooking utensils",
            "a kitchen with a stove, kettle and cupboards",
        ),
        conflict_words=("kitchen", "kitchenette"),
    ),
    "bedroom": RoomSpec(
        kind="bedroom",
        label="a bedroom",
        aliases=(
            "bedroom",
            "bedrooms",
            "bed room",
            "sleeping area",
        ),
        prompts=(
            "a photo of a bedroom",
            "a bedroom with a bed, pillows and a wardrobe",
            "a bedroom with a bedside table and curtains",
            "a modern bedroom with a bed",
        ),
        conflict_words=("bedroom",),
    ),
    "living_room": RoomSpec(
        kind="living_room",
        label="a living room",
        aliases=(
            "living room",
            "living rooms",
            "livingroom",
            "lounge",
            "lounge room",
            "sitting room",
            "sitting area",
            "family room",
        ),
        prompts=(
            "a photo of a living room",
            "a living room with a sofa, couch and coffee table",
            "a living room with an armchair and television",
            "a lounge with a sofa and cushions",
        ),
        conflict_words=("living room", "lounge", "sitting room"),
    ),
    "dining_room": RoomSpec(
        kind="dining_room",
        label="a dining room",
        aliases=(
            "dining room",
            "dining rooms",
            "dining area",
            "dining hall",
        ),
        prompts=(
            "a photo of a dining room",
            "a dining room with a dining table and chairs",
            "a dining table with place settings and chairs",
            "a dining area with a table and chairs",
        ),
        conflict_words=("dining room", "dining area", "dining hall"),
    ),
    "office": RoomSpec(
        kind="office",
        label="an office or study",
        aliases=(
            "office",
            "offices",
            "study",
            "studies",
            "study room",
            "home office",
            "workspace",
            "work room",
        ),
        prompts=(
            "a photo of an office",
            "an office room with a desk, computer and office chair",
            "a study room with a desk and bookshelves",
            "a home office with a desk and laptop",
        ),
        conflict_words=("office", "study room", "home office"),
    ),
    "hallway": RoomSpec(
        kind="hallway",
        label="a hallway or corridor",
        aliases=(
            "hallway",
            "hallways",
            "hall",
            "halls",
            "corridor",
            "corridors",
            "passage",
            "passageway",
            "entryway",
            "entrance hall",
        ),
        prompts=(
            "a photo of a hallway",
            "a corridor with doors along a narrow passage",
            "an indoor hallway with doors and a floor",
            "a building corridor or passageway",
        ),
        conflict_words=("hallway", "corridor", "passageway"),
    ),
    "laundry_room": RoomSpec(
        kind="laundry_room",
        label="a laundry room",
        aliases=(
            "laundry room",
            "laundry",
            "laundromat",
            "utility room",
            "washing room",
        ),
        prompts=(
            "a photo of a laundry room",
            "a laundry room with a washing machine and dryer",
            "a utility room with a washing machine",
            "a laundromat with rows of washing machines",
        ),
        conflict_words=("laundry room", "laundromat", "utility room"),
    ),
    "shop": RoomSpec(
        kind="shop",
        label="a shop or store",
        aliases=(
            "shop",
            "shops",
            "store",
            "stores",
            "convenience store",
            "supermarket",
            "retail store",
            "retail shop",
        ),
        prompts=(
            "a photo of a shop",
            "a shop with shelves of products and a counter",
            "a convenience store with shelves of goods",
            "a supermarket or retail store interior",
        ),
        conflict_words=("shop", "store", "supermarket"),
    ),
    "classroom": RoomSpec(
        kind="classroom",
        label="a classroom",
        aliases=(
            "classroom",
            "classrooms",
            "class room",
            "lecture room",
            "lecture hall",
            "teaching room",
            "school room",
        ),
        prompts=(
            "a photo of a classroom",
            "a classroom with desks, chairs and a blackboard",
            "a lecture room with rows of desks",
            "a school classroom with a whiteboard",
        ),
        conflict_words=("classroom", "lecture room", "lecture hall"),
    ),
    "waiting_room": RoomSpec(
        kind="waiting_room",
        label="a waiting room or lobby",
        aliases=(
            "waiting room",
            "waiting area",
            "waiting hall",
            "lobby",
            "reception",
            "reception area",
        ),
        prompts=(
            "a photo of a waiting room",
            "a waiting room with rows of chairs",
            "a hospital waiting room with seats",
            "a lobby or waiting area with benches",
        ),
        conflict_words=("waiting room", "waiting area", "lobby"),
    ),
    "stairwell": RoomSpec(
        kind="stairwell",
        label="a stairwell or staircase",
        aliases=(
            "stairwell",
            "stairwells",
            "staircase",
            "staircases",
            "stairway",
            "stairs",
        ),
        prompts=(
            "a photo of a stairwell",
            "indoor stairs with a handrail",
            "a staircase inside a building",
            "a stairway with steps and a railing",
        ),
        conflict_words=("stairwell", "staircase", "stairway"),
    ),
    "meeting_room": RoomSpec(
        kind="meeting_room",
        label="a meeting room",
        aliases=(
            "meeting room",
            "meeting rooms",
            "conference room",
            "board room",
            "boardroom",
        ),
        prompts=(
            "a photo of a meeting room",
            "a conference room with a long table and chairs",
            "a boardroom with a meeting table",
            "a meeting room with chairs around a table",
        ),
        conflict_words=("meeting room", "conference room", "boardroom"),
    ),
    "storage_room": RoomSpec(
        kind="storage_room",
        label="a storage room",
        aliases=(
            "storage room",
            "storage rooms",
            "storeroom",
            "store room",
            "closet",
        ),
        prompts=(
            "a photo of a storage room",
            "a storage room with shelves and boxes",
            "a small storeroom with shelves of items",
            "a closet with shelves and stored things",
        ),
        conflict_words=("storage room", "storeroom"),
    ),
    "garage": RoomSpec(
        kind="garage",
        label="a garage",
        aliases=("garage", "garages", "car park"),
        prompts=(
            "a photo of a garage",
            "a garage with a car and shelves",
            "an indoor car park with parking bays",
            "a residential garage interior",
        ),
        conflict_words=("garage", "car park"),
    ),
}

# Longest aliases first so "living room" wins over a shorter accidental match.
_ALIAS_TO_KIND: dict[str, str] = {}
for _spec in ROOM_SPECS.values():
    for _alias in _spec.aliases:
        _ALIAS_TO_KIND.setdefault(_alias, _spec.kind)
_ALIAS_ORDER = sorted(_ALIAS_TO_KIND, key=len, reverse=True)

_LEADING_ARTICLES = ("the ", "a ", "an ", "this ", "that ", "my ", "our ", "some ")


def normalize_room_phrase(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s'-]", " ", (text or "").lower().replace("’", "'"))
    cleaned = " ".join(cleaned.split()).strip()
    changed = True
    while changed:
        changed = False
        for article in _LEADING_ARTICLES:
            if cleaned.startswith(article):
                cleaned = cleaned[len(article) :].strip()
                changed = True
    return cleaned


def room_kind_from_phrase(text: str) -> str | None:
    """Map a spoken room name ("bathroom", "living room") to a room kind."""
    cleaned = normalize_room_phrase(text)
    if not cleaned:
        return None
    if cleaned in _ALIAS_TO_KIND:
        return _ALIAS_TO_KIND[cleaned]
    for alias in _ALIAS_ORDER:
        if re.search(rf"\b{re.escape(alias)}\b", cleaned):
            return _ALIAS_TO_KIND[alias]
    return None


def room_label(kind: str) -> str:
    spec = ROOM_SPECS.get(kind)
    return spec.label if spec is not None else "a room"


def room_conflict_words(kind: str) -> tuple[str, ...]:
    spec = ROOM_SPECS.get(kind)
    return spec.conflict_words if spec is not None else ()


def is_room_check_question(text: str) -> bool:
    """Whether an utterance asks to classify the current room yes/no."""
    spoken = normalize_room_phrase(text)
    if not spoken or "sign" in spoken.split():
        return False
    if not re.match(
        r"^(?:is (?:this|the|it)|is this room|is this place|am i|are we|"
        r"does (?:this|it)|do (?:this|it)|is (?:this|it) (?:supposed|meant))\b",
        spoken,
    ):
        return False
    return room_kind_from_phrase(spoken) is not None


def room_check_kind(text: str) -> str | None:
    if not is_room_check_question(text):
        return None
    return room_kind_from_phrase(text)


_ROOM_IDENTITY_PATTERNS = (
    r"\bwhat (?:is|'s) (?:this|the) (?:place|room|space|environment|location)\b",
    r"\bwhat (?:place|room|space|environment|location) is (?:this|it)\b",
    r"\bwhere (?:am i|are we)\b",
    r"\bwhere is this (?:place|room|space|location)\b",
    r"\bwhat (?:room|place|space|environment|location) (?:am i|are we) in\b",
    r"\b(?:what kind|what sort|what type|which kind|which type) of "
    r"(?:room|place|space|environment|location) "
    r"(?:is this|am i in|are we in)\b",
    r"\bwhich (?:room|place|space|environment|location) "
    r"(?:is this|am i in|are we in)\b",
    r"\bdescribe (?:this|the) (?:room|place|space|environment)\b",
    r"\btell me about (?:this|the) (?:room|place|space|environment)\b",
    r"\bwhat are (?:my|the) surroundings\b",
    r"\bdescribe (?:my|the) surroundings\b",
    r"\btell me what (?:room|place|space) this is\b",
    r"\bwhat am i looking at\b",
    r"\bwhat is in my view\b",
)


def asks_room_identity(text: str) -> bool:
    """Room-type identity questions ("what is this place?", "where am I?")."""
    spoken = normalize_room_phrase(text)
    if not spoken or asks_room_contents(spoken):
        return False
    return any(re.search(pattern, spoken) for pattern in _ROOM_IDENTITY_PATTERNS)


def asks_room_contents(text: str) -> bool:
    """Whole-room content questions ("what is inside?", "what is in here?")."""
    spoken = normalize_room_phrase(text)
    if not spoken:
        return False
    if re.search(
        r"\b(?:what|which)\s+(?:objects?|things?|items?)\s+"
        r"(?:are\s+)?(?:inside|in here|here)\b",
        spoken,
    ):
        return True
    if re.search(
        r"\b(?:what|which)(?:'s|s| is| are)\s+"
        r"(?:inside|in here|in this room|in this place|in this space|"
        r"inside this room|inside this place)(?:\s+here)?$",
        spoken,
    ):
        return True
    if re.search(
        r"\b(?:what|which)\s+(?:objects?|things?|items?)\s+"
        r"(?:are\s+)?(?:in|inside)\s+(?:this|the)\s+(?:room|place|space)\b",
        spoken,
    ):
        return True
    if re.search(
        r"\bwhat\s+(?:can|could|do)\s+(?:you|we|i)\s+see\s+"
        r"(?:inside|in here|in this room|in this place)\b",
        spoken,
    ):
        return True
    if re.search(
        r"\b(?:tell me|show me|name|list|describe)\s+"
        r"(?:what(?:'s| is| are)|the (?:objects?|things?|items?))\s+"
        r"(?:inside|in here|in this room|in this place)",
        spoken,
    ):
        return True
    if re.search(
        r"\b(?:what|which)(?:'s|s| is| are)\s+.*\b(?:inside|in)\s+"
        r"(?:the|this|my|our)\s+(?:room|place|space)(?:\s+here)?$",
        spoken,
    ):
        return True
    if re.search(r"\bwhat is in (?:this|the) (?:room|place|space)\b", spoken):
        return True
    if re.search(
        r"\bwhat (?:can|could|do) (?:you|we|i) see (?:in|inside)\s+"
        r"(?:this|the)\s+(?:room|place|space)\b",
        spoken,
    ):
        return True
    if re.search(
        r"\b(?:name|list)\s+(?:the\s+)?(?:objects?|things?|items?|objects?)\s+"
        r"(?:here|inside|in here)\b",
        spoken,
    ):
        return True
    return False
