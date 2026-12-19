# Author: David Li, SISHK

"""Words the assistant knows, grouped by where a user is likely to be.

YOLO only knows 80 COCO classes. MobileCLIP2 and the VLM can recognise much
more, but they need a vocabulary and a prompt. This module is that single
source of truth: everyday names, aliases, spoken forms, CLIP prompts, and the
Hong Kong transit/sign concepts the accessibility demo cares about.

No I/O and no model imports here: this is plain data plus pure helpers.
"""

from __future__ import annotations

from dataclasses import dataclass

# ------------------------------------------------------------------ objects

HOME_OBJECTS: tuple[str, ...] = (
    "cup",
    "mug",
    "glass",
    "glasses",
    "bottle",
    "water bottle",
    "bowl",
    "plate",
    "spoon",
    "fork",
    "knife",
    "chopsticks",
    "kettle",
    "pot",
    "pan",
    "oven",
    "microwave",
    "fridge",
    "sink",
    "tap",
    "toilet",
    "towel",
    "toothbrush",
    "toothpaste",
    "soap",
    "shampoo",
    "medicine",
    "pill",
    "tissue",
    "bin",
    "chair",
    "table",
    "desk",
    "sofa",
    "bed",
    "pillow",
    "blanket",
    "wardrobe",
    "door",
    "door handle",
    "window",
    "clock",
    "lamp",
    "light switch",
    "socket",
    "remote",
    "television",
    "phone",
    "charger",
    "cable",
    "keys",
    "wallet",
    "umbrella",
    "bag",
    "backpack",
    "shoes",
    "socks",
    "clothes",
    "book",
    "newspaper",
    "plant",
    "vase",
    "teddy bear",
    "scissors",
    "tape",
    "candle",
    "lighter",
    # clothing and laundry
    "shirt",
    "t-shirt",
    "sock",
    "socks",
    "trousers",
    "pants",
    "jeans",
    "jacket",
    "coat",
    "dress",
    "skirt",
    "sweater",
    "hat",
    "shoes",
    "towel",
    "clothes basket",
    # packaged products and appliances
    "carton",
    "can",
    "soup",
    "beans",
    "cereal",
    "bread",
    "milk",
    "fruit",
    "shampoo",
    "conditioner",
    "lotion",
    "washing machine",
    "dishwasher",
    "stove",
    "iron",
    "thermostat",
    "blinds",
    "curtain",
    "fridge magnet",
)

OFFICE_OBJECTS: tuple[str, ...] = (
    "desk",
    "chair",
    "monitor",
    "screen",
    "keyboard",
    "mouse",
    "mouse pad",
    "laptop",
    "printer",
    "scanner",
    "paper",
    "pen",
    "pencil",
    "highlighter",
    "stapler",
    "scissors",
    "tape",
    "folder",
    "binder",
    "notebook",
    "calculator",
    "headphones",
    "webcam",
    "projector",
    "bookshelf",
    "bookcase",
    "whiteboard",
    "marker",
    "phone",
    "charger",
    "cable",
    "mug",
    "cup",
    "water cooler",
    "bin",
    "clock",
    "id card",
    "badge",
    "umbrella",
    "bag",
    "backpack",
    "door",
    "lift",
    "stairs",
)

STREET_OBJECTS: tuple[str, ...] = (
    "road",
    "pavement",
    "kerb",
    "crossing",
    "traffic light",
    "street sign",
    "sign",
    "bus stop",
    "bus",
    "minibus",
    "tram",
    "taxi",
    "taxi stand",
    "car",
    "van",
    "truck",
    "motorcycle",
    "bicycle",
    "scooter",
    "person",
    "dog",
    "pram",
    "wheelchair",
    "bench",
    "bin",
    "bollard",
    "pole",
    "tree",
    "plant",
    "wall",
    "fence",
    "gate",
    "stairs",
    "escalator",
    "lift",
    "ramp",
    "puddle",
    "wet floor sign",
    "cone",
    "traffic cone",
    "barrier",
    "construction barrier",
    "scaffolding",
    "crosswalk",
    "zebra crossing",
    "curb cut",
    "kerb cut",
    "street lamp",
    "bus stop plate",
    "outdoor seating",
    "shop",
    "book shop",
    "restaurant",
    "door",
    "entrance",
    "exit",
    "building",
)

TRANSIT_OBJECTS: tuple[str, ...] = (
    "mtr",
    "mtr station",
    "station",
    "entrance",
    "exit",
    "platform",
    "train",
    "subway",
    "tunnel",
    "concourse",
    "turnstile",
    "ticket machine",
    "ticket",
    "escalator",
    "lift",
    "stairs",
    "toilet",
    "sign",
    "direction sign",
    "exit sign",
    "bus stop",
    "bus terminus",
    "minibus stop",
    "tram stop",
    "ferry pier",
    "taxi stand",
)

OBJECT_GROUPS: dict[str, tuple[str, ...]] = {
    "home": HOME_OBJECTS,
    "office": OFFICE_OBJECTS,
    "street": STREET_OBJECTS,
    "transit": TRANSIT_OBJECTS,
}

# Words the user may say that COCO labels differently. Keep this list aligned
# with ``SPEECH_LABELS`` below so a detector label and a user target meet.
TARGET_ALIASES: dict[str, str] = {
    "mug": "cup",
    "glass": "wine glass",
    "glasses": "glasses",
    "pair of glasses": "glasses",
    "eyeglasses": "glasses",
    "spectacles": "glasses",
    "pair of scissors": "scissors",
    "sofa": "couch",
    "settee": "couch",
    "phone": "cell phone",
    "cellphone": "cell phone",
    "mobile": "cell phone",
    "mobile phone": "cell phone",
    "screen": "tv",
    "television": "tv",
    "table": "dining table",
    "bag": "handbag",
    "rucksack": "backpack",
    "plant": "potted plant",
    "fridge": "refrigerator",
    "key": "keys",
    "face mask": "mask",
    "facemask": "mask",
    "hand sanitizer": "sanitiser",
    "sanitizer": "sanitiser",
    "rubbish bin": "bin",
    "trash can": "bin",
    "garbage bin": "bin",
    "tap": "sink",
    "light switch": "switch",
    "door handle": "handle",
    "tissue": "tissues",
    "pill": "medicine",
    "mtr sign": "sign",
    "exit sign": "exit",
    "direction sign": "sign",
    "book shelf": "bookshelf",
    "seat": "chair",
    "people": "person",
    "persons": "person",
    "men": "person",
    "women": "person",
    "children": "person",
    "kids": "person",
}

# Nouns that are already plural/uncountable; do not strip the trailing "s".
PLURAL_ONLY = frozenset({"glasses", "scissors", "clothes", "goggles", "pliers", "tongs"})

SPEECH_LABELS: dict[str, str] = {
    "dining table": "table",
    "couch": "sofa",
    "tv": "screen",
    "potted plant": "plant",
    "cell phone": "phone",
    "wine glass": "glass",
    "refrigerator": "fridge",
    "traffic light": "traffic light",
    "fire hydrant": "hydrant",
    "stop sign": "stop sign",
    "teddy bear": "teddy bear",
}

# --------------------------------------------------------------- transit cues

# Words that make a transcript worth repairing. A general question ("what is
# acid?") must not become "what is exit?", so the domain cue is required.
PLACE_CUES: frozenset[str] = frozenset(
    {
        "where",
        "which",
        "find",
        "look",
        "looking",
        "read",
        "sign",
        "signs",
        "exit",
        "exits",
        "entrance",
        "station",
        "mtr",
        "bus",
        "stop",
        "platform",
        "direction",
        "directions",
        "way",
        "out",
        "train",
        "trains",
        "subway",
        "tunnel",
        "concourse",
        "turnstile",
        "escalator",
        "lift",
        "toilet",
        "ticket",
        "gate",
        "street",
        "road",
        "airport",
        "ferry",
        "tram",
        "minibus",
        "taxi",
        "here",
        "nearby",
        "ahead",
    }
)

PRONOUNS: frozenset[str] = frozenset(
    {"it", "this", "that", "these", "those", "there"}
)

# ------------------------------------------------------------- sign concepts


@dataclass(frozen=True)
class SignConcept:
    """One zero-shot class for MobileCLIP2.

    ``key`` matches :class:`domain.signs.SignKind` values. Keeping it a string
    avoids a circular import between the lexicon and the sign parser.
    """

    key: str
    speech: str
    prompts: tuple[str, ...]


SIGN_CONCEPTS: tuple[SignConcept, ...] = (
    SignConcept(
        "exit",
        "MTR exit sign",
        (
            "a Hong Kong MTR station exit sign",
            "a green exit sign with white letters",
            "an illuminated exit sign in a subway station",
            "a sign with a green exit symbol",
        ),
    ),
    SignConcept(
        "entrance",
        "MTR station entrance",
        (
            "a Hong Kong MTR station entrance",
            "a subway station entrance with a red logo",
            "a train station entrance sign",
            "a station name sign above stairs",
        ),
    ),
    SignConcept(
        "direction",
        "train direction sign",
        (
            "a train station direction sign with an arrow",
            "a black sign with white text and an arrow",
            "a subway sign pointing to the trains",
            "an overhead sign in a train station",
        ),
    ),
    SignConcept(
        "bus_stop",
        "bus stop sign",
        (
            "a Hong Kong bus stop sign pole",
            "a bus stop sign on a pole beside the road",
            "a bus stop shelter with a route sign",
            "a yellow bus stop sign",
        ),
    ),
    SignConcept(
        "street",
        "street sign",
        (
            "a street name sign",
            "a road sign",
            "a green street name plate",
        ),
    ),
    SignConcept(
        "shop",
        "shop sign",
        (
            "a shop sign above a door",
            "a storefront sign",
            "a restaurant sign",
        ),
    ),
    SignConcept(
        "toilet",
        "toilet sign",
        (
            "a toilet sign",
            "a public washroom sign",
            "a men and women restroom sign",
        ),
    ),
)

SIGN_PROMPTS: dict[str, tuple[str, ...]] = {
    concept.key: concept.prompts for concept in SIGN_CONCEPTS
}

SIGN_SPEECH: dict[str, str] = {
    concept.key: concept.speech for concept in SIGN_CONCEPTS
}

# Words used by the sign parser and the place handler.
BUS_STOP_WORDS = ("bus stop", "bus terminus", "bus shelter", "kmb", "citybus")
MTR_WORDS = ("mtr", "station", "subway", "港铁", "地铁", "train")
EXIT_WORDS = ("exit", "出口")
ENTRANCE_WORDS = ("entrance", "entry", "入闸", "入口")
DIRECTION_WORDS = ("trains", "platform", "towards", "to the", "direction")


# ------------------------------------------------------------------ helpers


# Plural-only or uncountable nouns need a natural prompt; "a photo of a
# glasses" is worse than a targeted phrase.
CLIP_OVERRIDES: dict[str, tuple[str, ...]] = {
    "glasses": ("a photo of eyeglasses", "a pair of glasses"),
    "scissors": ("a photo of scissors", "a pair of scissors"),
    "clothes": ("a photo of clothes",),
    "keys": ("a photo of a key", "a bunch of keys"),
}


def _singular(word: str) -> str:
    """Cheap singular form for target matching (never a full lemmatiser)."""
    if len(word) <= 3:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def canonical_object(target: str) -> str:
    """Map an everyday/plural word onto the lexicon's canonical target."""
    cleaned = " ".join((target or "").lower().strip().split())
    if not cleaned:
        return ""
    for article in ("a ", "an ", "the ", "my ", "your ", "some ", "any "):
        if cleaned.startswith(article):
            cleaned = cleaned[len(article):].strip()
    alias = TARGET_ALIASES.get(cleaned)
    if alias:
        return alias
    if cleaned in PLURAL_ONLY:
        return cleaned
    singular = _singular(cleaned)
    return TARGET_ALIASES.get(singular, singular)


def object_words() -> frozenset[str]:
    """Every object name/alias the assistant can talk about."""
    words: set[str] = set()
    for group in OBJECT_GROUPS.values():
        words.update(group)
    words.update(TARGET_ALIASES)
    words.update(TARGET_ALIASES.values())
    words.update(SPEECH_LABELS)
    words.update(SPEECH_LABELS.values())
    return frozenset(words)


def is_object_word(word: str) -> bool:
    return canonical_object(word) in object_words()


def clip_prompts(target: str) -> tuple[str, ...]:
    """Prompt templates for one MobileCLIP2 text query.

    The canonical target is singular and article-free ("keys" -> "key"), which
    is what the CLIP text tower was trained on. A few plural-only nouns
    ("scissors") are kept as they are.
    """
    name = canonical_object(target)
    override = CLIP_OVERRIDES.get(name)
    if override:
        return override
    if (
        name
        and name.endswith("s")
        and len(name) > 3
        and not name.endswith(("ss", "us", "is", "ous"))
        and name not in {"scissors", "clothes", "goggles", "pliers", "tongs"}
    ):
        name = _singular(name)
    if not name:
        return ()
    return (
        f"a photo of a {name}",
        f"a photo of {name}",
        f"a close-up photo of a {name}",
    )


def concepts_for_group(group: str | None = None) -> tuple[str, ...]:
    """Object names for one setting, or for every setting."""
    if group is None:
        names: set[str] = set()
        for words in OBJECT_GROUPS.values():
            names.update(words)
        return tuple(sorted(names))
    return OBJECT_GROUPS.get(group, ())
