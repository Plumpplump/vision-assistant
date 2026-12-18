# Author: David Li, SISHK

"""Deterministic intent parsing.

Rules beat an LLM here: the vocabulary is small, the behaviour must be
predictable, and a wrong guess is worse than "didn't catch that".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

from .lexicon import PRONOUNS, canonical_object, object_words

ARTICLES = ("a ", "an ", "the ", "my ", "your ", "this ", "that ", "any ", "some ")


class Intent(str, Enum):
    SCENE = "scene"          # "what is in front of me"
    CHECK = "check"          # "is there a cup in front of me?"
    LOCATE = "locate"        # "where is the cup?"
    DESCRIBE = "describe"    # "describe the cup" / "describe it"
    FIND = "find"            # "I'm looking for a cup" (active search)
    MOTION = "motion"        # "is that car moving?" / "what is moving?"
    ACTIVITY = "activity"    # "what is that person doing?"
    SIGN = "sign"            # "what does the sign say?" / "where is exit B?"
    PLACE = "place"          # "is this a bus stop?" / "which station is this?"
    ROUTE = "route"          # "take me to Central" / "how do I get to the station"
    CITY = "city"            # "what city is this?" / "describe the skyline"
    SURFACE = "surface"      # "is this a road?" / "is this a promenade?"
    LIGHT = "light"          # "is the pedestrian light green?"
    GROUND = "ground"        # "is there a step ahead?" / "is the ground flat?"
    FLOOR = "floor"          # "what floor am I on?" / "read the floor sign"
    STOP = "stop"            # stop talking / stop searching
    MUTE = "mute"            # silence the alerts
    HELP = "help"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Request:
    intent: Intent
    target: str | None = None
    # A pronoun is kept separate from ``target`` so the conversation memory can
    # resolve "it" to what the user last asked about, not to the largest box.
    reference: str | None = None
    # Set for SIGN/PLACE requests: "exit", "entrance", "bus stop", "station", ...
    place: str | None = None
    exit_code: str | None = None
    # Set for ROUTE requests: the destination as spoken, minus articles and
    # filler ("take me to the nearest bus stop" -> "nearest bus stop").
    # A pronoun ("take me there") stays in ``reference`` instead, so navigation
    # can resolve it through conversation memory.
    destination: str | None = None

    @property
    def needs_target(self) -> bool:
        return self.intent in {Intent.FIND, Intent.DESCRIBE}


STOP_PREFIXES = ("stop", "quiet", "silence", "shut up", "enough", "cancel")
MUTE_PREFIXES = ("mute", "pause alerts", "no beeps", "alerts off", "be quiet")
HELP_PREFIXES = ("help", "what can you do", "commands", "how do i")

# Yes/no questions about the current view.
CHECK_PREFIXES = (
    "is there",
    "are there",
    "do you see",
    "can you see",
    "did you see",
    "do i have",
    "is my",
    "are my",
    "is it",
    "is this",
    "is that",
    "any",
)

# "where is X" answers from the current frame; "find X" starts a search.
LOCATE_PREFIXES = ("where is", "where are", "where's", "wheres")

LOCATION_SUFFIXES = (
    "in front of me",
    "in front",
    "ahead of me",
    "ahead",
    "around me",
    "near me",
    "here",
)

FIND_PREFIXES = (
    "find",
    "look for",
    "looking for",
    "search for",
    "locate",
    "can you find",
    "i want to find",
)

# Motion and person-action questions. These run before CHECK/LOCATE, otherwise
# "is that car moving" is treated as a request to locate an object called
# "car moving".
MOTION_PHRASES = (
    "is that car moving",
    "is the car moving",
    "is that car coming",
    "is the car coming",
    "is that car stopped",
    "is the car stopped",
    "is that bus moving",
    "is the bus moving",
    "is that bus coming",
    "is that person moving",
    "is the person moving",
    "is that person coming",
    "is anyone coming",
    "is someone coming",
    "is anything moving",
    "is something moving",
    "what is moving",
    "what's moving",
    "what is that car doing",
    "what is the car doing",
    "what is that bus doing",
    "what is that vehicle doing",
    "what is the vehicle doing",
)

ACTIVITY_PHRASES = (
    "what is that person doing",
    "what is the person doing",
    "what is he doing",
    "what is she doing",
    "what are they doing",
    "what is that man doing",
    "what is that woman doing",
    "what is that child doing",
    "what is the man doing",
    "what is the woman doing",
    "is that person walking",
    "is the person walking",
    "is that person standing",
    "is the person standing",
    "is that person sitting",
    "is the person sitting",
    "is that person falling",
    "is the person falling",
    "is anyone falling",
    "is someone falling",
    "did someone fall",
    "has someone fallen",
    "is anyone waving",
    "is that person waving",
    "is the person waving",
    "what is happening",
    "what is going on",
)

MOTION_TARGETS = (
    ("car", "car"),
    ("bus", "bus"),
    ("truck", "truck"),
    ("bicycle", "bicycle"),
    ("bike", "bicycle"),
    ("motorcycle", "motorcycle"),
    ("person", "person"),
    ("man", "person"),
    ("woman", "person"),
    ("child", "person"),
    ("vehicle", None),
    ("thing", None),
)

SCENE_PHRASES = (
    "what's in front",
    "what is in front",
    "whats in front",
    "in front of me",
    "what do you see",
    "what can you see",
    "what are you seeing",
    "what's around",
    "what is around",
    "what's around me",
    "what is around me",
    "what's ahead",
    "what is ahead",
    "anything in front of me",
    "anything in front",
    "is anything in front of me",
    "is there anything in front of me",
    "what is obstructing me",
    "what's obstructing me",
    "is anything obstructing me",
    "anything obstructing me",
    "obstructions in front of me",
    "obstructions of me",
    "obstructions around me",
    "obstructions",
    "anything in front of us",
    "is anything in front of us",
    "what is blocking me",
    "what is blocking my path",
    "is anything blocking my path",
    "what's blocking me",
    "is anything blocking me",
    "anything in my way",
    "is anything in my way",
    "what is in my way",
    "what's in my way",
    "anything ahead of me",
    "anything ahead",
    "around me",
    "ahead of me",
    "near me",
    "nearby",
    "scan",
    "look around",
    "look at",
    "describe the scene",
    "describe the room",
    "what's there",
    "what is there",
    "what's here",
    "what is here",
    "tell me what you see",
    "tell me what's in front",
)

DESCRIBE_PREFIXES = (
    "describe",
    "tell me about",
    "tell me more about",
    "what does it look like",
    "what does the",
    "what is this",
    "what's this",
    "what is that",
    "what's that",
    "what colour is",
    "what color is",
    "how big is",
    "how far is",
)

# ------------------------------------------------------------ signs and places
# These are answered by the sign/place harness (OpenCV sign shapes + MobileCLIP2
# + the VLM). They must run before CHECK/LOCATE, otherwise "where is the exit"
# is treated as a request to locate a COCO object called "exit".
SIGN_READ_PHRASES = (
    "what does the sign say",
    "what does this sign say",
    "what does the sign read",
    "what does this sign read",
    "what does this read",
    "what does it say",
    "what does this say",
    "what is written on the sign",
    "what is written",
    "what's written",
    "read the sign",
    "read this sign",
    "look at the sign",
    "look at this sign",
    "read this",
    "read it",
    "what does the board say",
)

SIGN_TYPE_PHRASES = (
    "what type of sign",
    "what kind of sign",
    "what sort of sign",
    "is this a direction sign",
    "is this a sign",
    "is this an exit sign",
    "is this the exit sign",
    "is this an exit",
    "is this the exit",
    "is this a toilet",
    "is this the toilet",
    "is this a bathroom",
    "is this the bathroom",
    "is there an exit",
    "is there a sign",
    "do you see an exit",
    "can you see the exit",
)

SIGN_LOCATE_PREFIXES = (
    "which direction is this exit",
    "which direction is the exit",
    "which direction is this sign",
    "which direction is the sign",
    "which way is this sign",
    "which way is the sign",
    "which direction is it",
    "which way does it point",
    "which way is the exit",
    "which direction is this",
    "which way is this",
    "where is the way out",
    "where's the way out",
    "how do i get out",
    "where is the exit",
    "where's the exit",
    "where is the sign",
    "where's the sign",
    "where is a sign",
    "where are the exits",
    "where are exit signs",
    "where is exit",
    "where's exit",
    "which exit",
    "which direction is this entrance",
    "which direction is the entrance",
    "where is the platform",
    "where's the platform",
    "where is the toilet",
    "where's the toilet",
    "where is the bathroom",
    "where's the bathroom",
    "where is the washroom",
    "where's the washroom",
)

PLACE_PHRASES = (
    "is this a bus stop",
    "is this the bus stop",
    "is there a bus stop",
    "do you see a bus stop",
    "can you see a bus stop",
    "am i at a bus stop",
    "am i at the bus stop",
    "where is the bus stop",
    "where's the bus stop",
    "where are the bus stops",
    "is this an mtr station",
    "is this the mtr station",
    "is this a train station",
    "is this the train station",
    "is this an mtr",
    "is this the mtr",
    "is this a station",
    "is this the station",
    "is there a station",
    "am i at the station",
    "am i at an mtr station",
    "is this an entrance",
    "is this the entrance",
    "where is the station",
    "where's the station",
    "where is the mtr",
    "where's the mtr",
    "where is the entrance",
    "where's the entrance",
    "where are the mtr entrances",
    "what station is this",
    "which station is this",
)

# "Where am I?" in a room is a scene-description question, not an MTR sign
# lookup. Keep these separate from PLACE_PHRASES so a normal room cannot be
# sent to the Hong Kong sign harness.
ROOM_PHRASES = (
    "what is this place",
    "what's this place",
    "what place is this",
    "where am i",
    "where are we",
    "what room is this",
    "what's this room",
    "which room is this",
    "what room am i in",
    "what kind of room is this",
    "what kind of place is this",
    "describe this room",
    "describe the room",
    "describe this place",
    "describe the place",
    "tell me about this room",
    "tell me about this place",
    "what is in this room",
    "what's in this room",
    "what is this environment",
    "what's this environment",
    "what is the environment",
    "describe the environment",
    "describe this environment",
    "what are my surroundings",
    "what are the surroundings",
    "describe my surroundings",
    "describe the surroundings",
    "what is in this area",
    "what is in this space",
    "what am i looking at",
    "what is in my view",
    "what is in front of us",
    "what's in front of us",
)

# ---------------------------------------------------------------- navigation
# "I want to go to X" is the same request as "take me to X" and "how do I get
# to X". Keep the list explicit: a destination is a place the route engine can
# look up, and a wrong route request is worse than "didn't catch that".
ROUTE_PREFIXES = (
    "take me to",
    "bring me to",
    "lead me to",
    "guide me to",
    "walk me to",
    "navigate me to",
    "navigate to",
    "route me to",
    "route to",
    "direct me to",
    "get me to",
    "help me get to",
    "help me reach",
    "give me directions to",
    "give me the directions to",
    "i need directions to",
    "i'd like directions to",
    "id like directions to",
    "i would like directions to",
    "can you give me directions to",
    "could you give me directions to",
    "could you tell me the way to",
    "directions to",
    "directions for",
    "show me the way to",
    "tell me the way to",
    "find the way to",
    "find my way to",
    "trying to find my way to",
    "i am trying to find my way to",
    "i'm trying to find my way to",
    "trying to get to",
    "i am trying to get to",
    "i'm trying to get to",
    "trying to go to",
    "i am trying to go to",
    "i'm trying to go to",
    "what is the best way to get to",
    "what's the best way to get to",
    "what is the quickest way to get to",
    "what's the quickest way to get to",
    "what is the fastest way to get to",
    "what's the fastest way to get to",
    "what is the easiest way to get to",
    "what's the easiest way to get to",
    "best way to get to",
    "quickest way to get to",
    "fastest way to get to",
    "point me to",
    "i am heading to",
    "i'm heading to",
    "i am going to",
    "i'm going to",
    "we are going to",
    "we're going to",
    "which way do i go to get to",
    "how do i get to",
    "how do i go to",
    "how can i get to",
    "how can i go to",
    "how could i get to",
    "how would i get to",
    "how should i get to",
    "how to get to",
    "how to go to",
    "what is the way to",
    "what's the way to",
    "where is the way to",
    "which way to",
    "which way do i go to",
    "i want to go to",
    "i wanna go to",
    "i want to get to",
    "i would like to go to",
    "i would like to get to",
    "i'd like to go to",
    "i'd like to get to",
    "id like to go to",
    "i need to go to",
    "i need to get to",
    "i have to get to",
    "can you take me to",
    "could you take me to",
    "can you guide me to",
    "could you guide me to",
    "can you show me the way to",
    "could you show me the way to",
    "can we go to",
    "could we go to",
    "shall we go to",
    "let's go to",
    "lets go to",
)

# "I want to go home" has no "to". Only accept a small, safe set of bare
# destinations here; "I want to go see a film" must not become a route.
ROUTE_BARE_PREFIXES = (
    "i want to go",
    "i wanna go",
    "i would like to go",
    "i'd like to go",
    "id like to go",
    "i need to go",
    "i have to go",
    "how do i get",
    "how do i go",
    "how can i get",
    "how can i go",
    "how to get",
    "how to go",
    "take me",
    "get me",
    "walk me",
    "guide me",
    "help me get",
)

BARE_DESTINATIONS = frozenset(
    {
        "home",
        "downtown",
        "outside",
        "upstairs",
        "downstairs",
        "back",
        "straight",
        "north",
        "south",
        "east",
        "west",
    }
)

# "I want to go now" / "I want to go see a film" are not destinations. Ask
# "where?" instead of routing to a verb or an adverb.
ROUTE_EMPTY_DESTINATIONS = frozenset(
    {
        "go",
        "going",
        "walk",
        "walking",
        "leave",
        "start",
        "head",
        "get",
        "now",
        "sleep",
    }
)
ROUTE_VERB_PREFIXES = (
    "go ",
    "going ",
    "leave ",
    "start ",
    "be ",
    "have ",
    "take ",
    "feel ",
    "look ",
    "seem ",
    "become ",
    "try ",
    "keep ",
    "let ",
    "put ",
    "give ",
    "come ",
    "see ",
    "watch ",
    "visit ",
    "meet ",
    "call ",
    "buy ",
    "eat ",
    "sleep ",
    "cook ",
    "make ",
    "do ",
    "use ",
    "fix ",
    "open ",
    "clean ",
    "find ",
    "learn ",
    "play ",
    "write ",
    "read ",
    "solve ",
    "connect ",
    "install ",
    "set ",
    "turn ",
    "change ",
    "reset ",
    "configure ",
    "book ",
    "order ",
    "send ",
    "pay ",
    "apply ",
    "ask ",
    "talk ",
    "speak ",
    "say ",
    "tell ",
)

# "which way do I go to get to Central" leaves "get to Central" behind.
ROUTE_DESTINATION_LEADINS = (
    "to ",
    "towards ",
    "toward ",
    "into ",
    "get to ",
    "go to ",
    "going to ",
    "walk to ",
    "head to ",
    "heading to ",
    "travel to ",
    "reach ",
)

DESTINATION_PRONOUNS = frozenset({"there", "here", "this place", "that place"})

# "the nearest bus stop" keeps "nearest": it changes which place is meant.
DESTINATION_ARTICLES = ("a ", "an ", "the ", "my ", "your ", "any ", "some ")

ROUTE_MOVEMENT_WORDS = frozenset(
    {
        "go",
        "goes",
        "going",
        "get",
        "getting",
        "reach",
        "travel",
        "walk",
        "head",
        "navigate",
        "drive",
        "ride",
        "take",
        "way",
        "bus",
        "train",
        "mtr",
    }
)

ROUTE_KEYWORD_CUES = frozenset(
    {
        "how",
        "which",
        "what",
        "can",
        "could",
        "would",
        "should",
        "want",
        "wanna",
        "need",
        "please",
        "take",
        "guide",
        "show",
        "navigate",
        "directions",
    }
)

DESTINATION_TAILS = (
    " please",
    " now",
    " for me",
    " thanks",
    " thank you",
    " as well",
)

# "central from here" / "central via the tunnel" is still a destination.
DESTINATION_SEPARATORS = (" from ", " via ", " by ")

CITY_PHRASES = (
    "what city is this",
    "what city am i in",
    "which city is this",
    "which city am i in",
    "is this hong kong",
    "am i in hong kong",
    "describe the skyline",
    "what is the skyline",
    "what's the skyline",
    "describe this skyline",
    "what buildings are these",
    "what are these buildings",
    "what building is that",
    "what is that building",
    "describe the city",
    "describe this city",
    "what street is this",
    "which street is this",
    "where is this street",
    "describe this area",
    "describe the area",
    "what is this area",
    "what's this area",
    "what district is this",
    "which district is this",
    "describe the district",
)

SURFACE_PHRASES = (
    "is this a road",
    "am i on a road",
    "is this a street",
    "am i on a street",
    "is this a promenade",
    "is this a waterfront",
    "am i on a promenade",
    "am i on a waterfront",
    "is this a sidewalk",
    "am i on a sidewalk",
    "what am i walking on",
    "is this a road or a promenade",
    "is this a promenade or a road",
)

# The traffic-light answer is deliberately a *reading*, never permission.
# "Can I cross" reaches this intent so it gets the cautious answer instead of
# falling through to a free-form VLM reply.
LIGHT_PHRASES = (
    "is the light red",
    "is the light green",
    "is that light red",
    "is that light green",
    "is the traffic light red",
    "is the traffic light green",
    "is the pedestrian light red",
    "is the pedestrian light green",
    "is the crossing light red",
    "is the crossing light green",
    "what colour is the light",
    "what color is the light",
    "what colour is that light",
    "what color is that light",
    "what colour is the traffic light",
    "what color is the traffic light",
    "what is the light doing",
    "what is the traffic light doing",
    "pedestrian light",
    "traffic light",
    "crossing light",
    "crossing signal",
    "is it safe to cross",
    "is it safe to cross the road",
    "can i cross",
    "can i cross the road",
    "should i cross",
    "when can i cross",
    "may i cross",
)

GROUND_PHRASES = (
    "is there a step",
    "are there steps",
    "is there a step ahead",
    "are there steps ahead",
    "any steps ahead",
    "is there a kerb",
    "is there a curb",
    "is there a kerb ahead",
    "is there a curb ahead",
    "is there a drop",
    "is there a drop ahead",
    "is there a ledge",
    "is the ground flat",
    "is the ground level",
    "is the floor flat",
    "is the path flat",
    "is the path clear",
    "is there a slope",
    "is there a ramp",
    "is there a step down",
    "is there a step up",
    "what is the ground like",
    "describe the ground",
)

FLOOR_PHRASES = (
    "what floor",
    "which floor",
    "what level",
    "which level",
    "read the floor",
    "read this floor",
    "read the level",
    "floor sign",
    "floor number",
    "what floor am i on",
    "which floor am i on",
    "am i on the ground floor",
    "am i on a high floor",
    "am i upstairs",
    "am i downstairs",
)

EXIT_CODE = re.compile(r"\b(?:exit\s+|出口\s*)([a-z])\b")

SCENE_TARGETS = {
    "it",
    "this",
    "that",
    "these",
    "those",
    "scene",
    "room",
    "everything",
    "anything",
    "something",
    "any object",
    "objects",
    "things",
    "thing",
    "picture",
    "photo",
    "image",
    "view",
    "obstruction",
    "obstructions",
    "blockage",
    "blockages",
    "hazard",
    "hazards",
    "environment",
    "surroundings",
    "surrounding",
    "area",
    "space",
    "place",
}

PUNCTUATION = re.compile(r"[^\w\s'-]")
WHITESPACE = re.compile(r"\s+")

# Conversational lead-ins that carry no intent. "can you tell me where am i"
# must behave like "where am i"; plain "can you see" is deliberately NOT
# stripped because it is a CHECK prefix.
LEADINS = (
    "can you tell me ",
    "could you tell me ",
    "would you tell me ",
    "can you let me know ",
    "do you know ",
    "please tell me ",
    "please ",
    "i want to know ",
    "i am asking ",
    "i asked ",
    "am i ",
)

KNOWN_OBJECTS = object_words()


def _strip_leadins(text: str) -> str:
    """Remove fillers only when a clear question/command follows."""
    cleaned = text
    changed = True
    while changed:
        changed = False
        for prefix in LEADINS:
            if not cleaned.startswith(prefix):
                continue
            rest = cleaned[len(prefix) :].strip()
            if not rest:
                continue
            first = rest.split()[0]
            if prefix == "am i " and first not in {
                "can",
                "could",
                "do",
                "where",
                "what",
                "which",
                "how",
            }:
                continue
            if prefix.endswith("tell me ") and first not in {
                "where",
                "what",
                "which",
                "how",
                "is",
                "are",
                "do",
                "can",
            }:
                # "can you tell me about the room" keeps "about" so the
                # DESCRIBE fallback can see it.
                continue
            cleaned = rest
            changed = True
    return cleaned


def normalize(text: str) -> str:
    # Normalise the curly apostrophe before punctuation stripping. The
    # PUNCTUATION class does not contain "'", so doing this in the other order
    # turned "what’s" into "what s" and lost the contraction.
    cleaned = (text or "").lower().replace("’", "'")
    cleaned = PUNCTUATION.sub(" ", cleaned)
    return WHITESPACE.sub(" ", cleaned).strip()


def _strip_target(fragment: str) -> str:
    target = fragment.strip()
    changed = True
    while changed:
        changed = False
        for article in ARTICLES:
            if target.startswith(article):
                target = target[len(article):].strip()
                changed = True
    return target


def _starts_with(text: str, prefixes: tuple[str, ...]) -> str | None:
    for prefix in prefixes:
        if text == prefix:
            return ""
        if text.startswith(prefix + " "):
            return text[len(prefix):].strip()
    return None


def _clean_target(fragment: str) -> str:
    """Strip location phrases, trailing clauses and articles from a noun."""
    target = fragment.strip()
    for suffix in LOCATION_SUFFIXES:
        if target.endswith(" " + suffix):
            target = target[: -(len(suffix) + 1)].strip()
        elif target == suffix:
            return ""
    for separator in (" on the ", " on my ", " in the ", " near ", " at "):
        if separator in target:
            target = target.split(separator)[0]
    # "what does the cup look like" leaves "cup look like" behind.
    for tail in (" look like", " looks like", " be like"):
        if target.endswith(tail):
            target = target[: -len(tail)].strip()
    for tail in (" is", " are"):
        if target.endswith(tail):
            target = target[: -len(tail)].strip()
    return _strip_target(target)


def _contains(text: str, phrases: tuple[str, ...]) -> str | None:
    for phrase in phrases:
        if phrase in text:
            return phrase
    return None


def _sign_target(spoken: str) -> str:
    if "exit" in spoken or "way out" in spoken or "get out" in spoken:
        return "exit"
    if "entrance" in spoken:
        return "entrance"
    if "platform" in spoken:
        return "platform"
    if "toilet" in spoken or "bathroom" in spoken or "washroom" in spoken:
        return "toilet"
    if "direction" in spoken:
        return "direction"
    return "sign"


def _parse_sign(spoken: str) -> Request | None:
    """Read/identify/route to a sign (Hong Kong MTR and bus stops)."""
    reading = _contains(spoken, SIGN_READ_PHRASES) is not None
    words = spoken.split()
    if not reading and ("sign" in words or "signs" in words) and (
        "what does" in spoken or spoken.startswith(("read", "tell me"))
    ):
        reading = True
    if reading:
        return Request(
            Intent.SIGN,
            target="sign",
            place=_sign_target(spoken),
        )

    phrase = _contains(spoken, SIGN_TYPE_PHRASES)
    if phrase is not None:
        return Request(Intent.SIGN, target=_sign_target(spoken))

    for prefix in SIGN_LOCATE_PREFIXES:
        if spoken.startswith(prefix):
            code = EXIT_CODE.search(spoken)
            return Request(
                Intent.SIGN,
                target=_sign_target(spoken),
                exit_code=code.group(1).upper() if code else None,
            )
    return None


def _clean_destination(fragment: str) -> str:
    """Strip filler from a destination without destroying its meaning.

    Unlike :func:`_clean_target`, "this place"/"that place" are kept (they are
    pronouns resolved by memory), and "near me"/"nearest" are kept because
    they change which place the user means.
    """
    dest = fragment.strip()
    changed = True
    while changed:
        changed = False
        for lead in ROUTE_DESTINATION_LEADINS:
            if dest.startswith(lead):
                dest = dest[len(lead) :].strip()
                changed = True
        for article in DESTINATION_ARTICLES:
            if dest.startswith(article):
                dest = dest[len(article) :].strip()
                changed = True
    for tail in DESTINATION_TAILS:
        if dest.endswith(tail):
            dest = dest[: -len(tail)].strip()
    for separator in DESTINATION_SEPARATORS:
        if separator in dest:
            dest = dest.split(separator)[0].strip()
    return dest


def _valid_destination(dest: str) -> bool:
    return bool(
        dest
        and dest not in ROUTE_EMPTY_DESTINATIONS
        and not dest.startswith(ROUTE_VERB_PREFIXES)
    )


def _route_request(destination: str) -> Request:
    dest = _clean_destination(destination)
    if dest in DESTINATION_PRONOUNS:
        return Request(Intent.ROUTE, reference=dest)
    if not _valid_destination(dest):
        return Request(Intent.ROUTE)  # a route was requested; ask "where?"
    return Request(Intent.ROUTE, destination=dest)


def _parse_route(spoken: str) -> Request | None:
    """Understand "go to X" paraphrases before sign/place questions.

    Examples: "take me to Central", "I want to go to the nearest bus stop",
    "how do I get to Exit B", "can you guide me to the station". The
    destination is kept as spoken; resolving it to a place is the navigation
    layer's job.
    """
    for prefix in ROUTE_PREFIXES:
        rest = _starts_with(spoken, (prefix,))
        if rest is None:
            continue
        if not rest:
            return Request(Intent.ROUTE)  # "take me to" -> ask where
        dest = _clean_destination(rest)
        if dest in DESTINATION_PRONOUNS or _valid_destination(dest):
            return _route_request(dest)
        return None
    for prefix in ROUTE_BARE_PREFIXES:
        rest = _starts_with(spoken, (prefix,))
        if rest is None:
            continue
        dest = _clean_destination(rest)
        if dest in DESTINATION_PRONOUNS or dest in BARE_DESTINATIONS:
            return _route_request(dest)
    return None


def _parse_route_fuzzy(spoken: str) -> Request | None:
    """Route prefix with one ASR edit ("how do I git to Central")."""
    tokens = spoken.split()
    for prefix in ROUTE_PREFIXES:
        rest = _fuzzy_prefix(tokens, prefix)
        if rest is None:
            continue
        dest = _clean_destination(rest)
        if not rest or dest in DESTINATION_PRONOUNS or _valid_destination(dest):
            return _route_request(dest)
        return None
    return None


def _route_from_keywords(spoken: str) -> Request | None:
    """Catch natural wordings the fixed prefixes miss ("how can I reach X").

    Deliberately narrower than :func:`_keyword_request`: it needs a movement
    word plus a question/desire cue, and it refuses yes/no visibility
    questions, so "can you see a bus to Central" stays a CHECK.
    """
    # Contractions keep their apostrophe in normalize(), but the cue words do
    # not: "what's the best way to Central" must still see "what".
    words = spoken.replace("'", " ").split()
    if not words:
        return None
    if spoken.startswith(
        ("is there", "are there", "do you see", "can you see", "did you see")
    ):
        return None
    first = words[0]
    if first not in ROUTE_KEYWORD_CUES:
        desire = bool(
            {"want", "wanna", "need", "like", "trying", "heading", "going"}
            & set(words)
        )
        if not (first == "i" and desire):
            return None
    if not set(words) & ROUTE_MOVEMENT_WORDS:
        return None

    if " to " in f" {spoken} ":
        dest = _clean_destination(spoken.rsplit(" to ", 1)[1])
        if dest in DESTINATION_PRONOUNS or _valid_destination(dest):
            return _route_request(dest)
        return None
    for marker in (" reach ", " towards ", " toward "):
        if marker in f" {spoken} ":
            dest = _clean_destination(f" {spoken} ".split(marker)[-1])
            if dest in DESTINATION_PRONOUNS or _valid_destination(dest):
                return _route_request(dest)
            return None
    for verb in ("get", "go", "walk", "head", "drive", "navigate", "travel"):
        marker = f" {verb} "
        if marker in f" {spoken} ":
            dest = _clean_destination(f" {spoken} ".split(marker)[-1])
            if dest in BARE_DESTINATIONS:
                return _route_request(dest)
    return None


def _parse_place(spoken: str) -> Request | None:
    phrase = _contains(spoken, PLACE_PHRASES)
    if phrase is None:
        return None
    if "bus" in spoken:
        place = "bus stop"
    elif "entrance" in spoken:
        place = "mtr entrance"
    elif "station" in spoken or "mtr" in spoken or "where am i" in spoken:
        place = "mtr station"
    else:
        place = "place"
    return Request(Intent.PLACE, target=place)


def _motion_target(spoken: str) -> str | None:
    words = set(spoken.split())
    for word, target in MOTION_TARGETS:
        if word in words:
            return target
    return None


def _parse_motion(spoken: str) -> Request | None:
    if _contains(spoken, MOTION_PHRASES) is None:
        return None
    return Request(Intent.MOTION, target=_motion_target(spoken))


def _parse_activity(spoken: str) -> Request | None:
    if _contains(spoken, ACTIVITY_PHRASES) is None:
        return None
    return Request(Intent.ACTIVITY, target="person")


def parse(text: str) -> Request:
    spoken = _strip_leadins(normalize(text))
    if not spoken:
        return Request(Intent.UNKNOWN)

    # Route paraphrases and sign lookups run before controls: "help me get to
    # Central" is a route, and "how do I get out?" is a sign question, not
    # HELP. A bare "help" still is HELP because no route/sign rule matches it.
    route_request = (
        _parse_route(spoken)
        or _parse_route_fuzzy(spoken)
        or _route_from_keywords(spoken)
    )
    if route_request is not None:
        return route_request

    if _contains(spoken, CITY_PHRASES) is not None:
        return Request(Intent.CITY)

    if _contains(spoken, SURFACE_PHRASES) is not None:
        return Request(Intent.SURFACE)

    if _contains(spoken, LIGHT_PHRASES) is not None:
        return Request(Intent.LIGHT)

    if _contains(spoken, GROUND_PHRASES) is not None:
        return Request(Intent.GROUND)

    if _contains(spoken, FLOOR_PHRASES) is not None:
        return Request(Intent.FLOOR)

    sign_request = _parse_sign(spoken)
    if sign_request is not None:
        return sign_request

    for prefixes, intent in (
        (STOP_PREFIXES, Intent.STOP),
        (MUTE_PREFIXES, Intent.MUTE),
        (HELP_PREFIXES, Intent.HELP),
    ):
        if _starts_with(spoken, prefixes) is not None:
            return Request(intent)
    if _contains(spoken, ROOM_PHRASES) is not None:
        return Request(Intent.DESCRIBE, None)
    motion_request = _parse_motion(spoken)
    if motion_request is not None:
        return motion_request
    activity_request = _parse_activity(spoken)
    if activity_request is not None:
        return activity_request
    place_request = _parse_place(spoken)
    if place_request is not None:
        return place_request

    for prefix in CHECK_PREFIXES:
        rest = _starts_with(spoken, (prefix,))
        if rest is None:
            continue
        fragment = rest
        target = _clean_target(fragment)
        if not target:
            # "is it here?" / "is this nearby?" keeps the pronoun for memory
            # instead of degrading to a generic scene summary.
            pronoun = next(
                (word for word in prefix.split() if word in PRONOUNS),
                None,
            )
            rest = WHITESPACE.sub(" ", fragment.strip().lower())
            if pronoun and (
                not rest or rest in {"here", "there", "nearby", "close"}
            ):
                return Request(Intent.CHECK, None, reference=pronoun)
        if target in PRONOUNS:
            return Request(Intent.CHECK, None, reference=target)
        if not target or target in SCENE_TARGETS or target == "any":
            return Request(Intent.SCENE)
        return Request(Intent.CHECK, target)

    for prefix in LOCATE_PREFIXES:
        if not spoken.startswith(prefix):
            continue
        target = _clean_target(spoken[len(prefix) :])
        if target in PRONOUNS:
            return Request(Intent.LOCATE, None, reference=target)
        if target and target not in SCENE_TARGETS:
            return Request(Intent.LOCATE, target)

    for prefix in FIND_PREFIXES:
        index = spoken.find(prefix)
        if index == -1:
            continue
        fragment = spoken[index + len(prefix):].strip()
        target = _clean_target(fragment)
        if target in PRONOUNS:
            return Request(Intent.FIND, None, reference=target)
        if target:
            return Request(Intent.FIND, target)

    if _contains(spoken, SCENE_PHRASES) and not _starts_with(
        spoken, DESCRIBE_PREFIXES
    ):
        return Request(Intent.SCENE)

    for phrase, reference in (
        ("what is this", "this"),
        ("what's this", "this"),
        ("what is that", "that"),
        ("what's that", "that"),
        ("what does it look like", "it"),
        ("what does that look like", "that"),
        ("how does it look", "it"),
    ):
        if spoken == phrase:
            return Request(Intent.DESCRIBE, None, reference=reference)

    for prefix in DESCRIBE_PREFIXES:
        if spoken.startswith(prefix):
            fragment = _clean_target(spoken[len(prefix):])
            if fragment in PRONOUNS:
                return Request(Intent.DESCRIBE, None, reference=fragment)
            if fragment in {"scene", "room"}:
                return Request(Intent.SCENE)
            if fragment and fragment not in SCENE_TARGETS:
                return Request(Intent.DESCRIBE, fragment)
            return Request(Intent.DESCRIBE)

    if _contains(spoken, SCENE_PHRASES):
        return Request(Intent.SCENE)

    # A clear domain keyword question ("where the exit is") must win over
    # tolerant matching, which can mistake "where the" for "where's".
    keyword = _keyword_request(spoken)
    if keyword is not None:
        return keyword

    tolerant = _parse_tolerant(spoken)
    if tolerant is not None:
        return tolerant

    return Request(Intent.UNKNOWN)


ROOM_KEYWORDS = frozenset(
    {
        "room",
        "place",
        "environment",
        "surroundings",
        "surrounding",
        "area",
        "space",
        "location",
        "view",
    }
)


def _keyword_request(spoken: str) -> Request | None:
    """Intent fallback for natural ASR wording outside the exact templates.

    Only fires on a clear question cue plus a known domain word, so background
    chatter cannot invent a command. Examples: "where the cup is",
    "what environment is this", "tell me about the room".
    """
    words = set(spoken.split())
    has_question = bool(
        words
        & {
            "what",
            "where",
            "which",
            "how",
            "describe",
            "tell",
            "show",
            "explain",
        }
    ) or ("about" in words and bool(words & ROOM_KEYWORDS))
    if not has_question:
        return None

    if words & {"exit", "exits"} and words & {"where", "which"}:
        code = EXIT_CODE.search(spoken)
        return Request(
            Intent.SIGN,
            target="exit",
            exit_code=code.group(1).upper() if code else None,
        )
    if words & {"sign", "signs"}:
        return Request(Intent.SIGN, target="sign")
    if words & {"bus", "station", "mtr", "entrance"}:
        if "bus" in words:
            place = "bus stop"
        elif "entrance" in words:
            place = "mtr entrance"
        else:
            place = "mtr station"
        return Request(Intent.PLACE, target=place)

    if words & ROOM_KEYWORDS:
        return Request(Intent.DESCRIBE, None)

    if "where" in words:
        fragment = spoken.split("where", 1)[1]
        target = _clean_target(fragment)
        if target in PRONOUNS:
            return Request(Intent.LOCATE, None, reference=target)
        if target and canonical_object(target) in KNOWN_OBJECTS:
            return Request(Intent.LOCATE, target)

    if words & {"see", "look", "looking", "view", "front", "around"}:
        return Request(Intent.SCENE)

    return None


def _fuzzy_prefix(tokens: list[str], phrase: str) -> str | None:
    """Match a command prefix allowing one edit across the whole phrase.

    ASR errors are usually one phoneme or one word ("can you fine the cup",
    "do you sea my keys"). Exact matching is tried first; this only runs when
    nothing else matched. Short single-word prefixes stay exact ("step" must
    not become "stop"); longer ones ("describe", "silence") tolerate one edit.
    """
    wanted = phrase.split()
    if not wanted or len(tokens) < len(wanted):
        return None
    limit = 1 if len(wanted) > 1 or len(wanted[0]) >= 5 else 0
    edits = sum(
        _word_distance(tokens[index], wanted[index])
        for index in range(len(wanted))
    )
    if edits > limit:
        return None
    return " ".join(tokens[len(wanted):])


def _parse_tolerant(spoken: str) -> Request | None:
    tokens = spoken.split()

    for prefixes, intent in (
        (STOP_PREFIXES, Intent.STOP),
        (MUTE_PREFIXES, Intent.MUTE),
        (HELP_PREFIXES, Intent.HELP),
    ):
        for prefix in prefixes:
            if _fuzzy_prefix(tokens, prefix) is not None:
                return Request(intent)

    for prefix in CHECK_PREFIXES:
        rest = _fuzzy_prefix(tokens, prefix)
        if rest is None:
            continue
        target = _clean_target(rest)
        if not target or target in SCENE_TARGETS or target == "any":
            return Request(Intent.SCENE)
        return Request(Intent.CHECK, target)

    for prefix in LOCATE_PREFIXES:
        rest = _fuzzy_prefix(tokens, prefix)
        if rest is None:
            continue
        target = _clean_target(rest)
        if target and target not in SCENE_TARGETS:
            return Request(Intent.LOCATE, target)

    for prefix in FIND_PREFIXES:
        rest = _fuzzy_prefix(tokens, prefix)
        if rest is None:
            continue
        target = _clean_target(rest)
        if target:
            return Request(Intent.FIND, target)

    for prefix in DESCRIBE_PREFIXES:
        rest = _fuzzy_prefix(tokens, prefix)
        if rest is None:
            continue
        fragment = _strip_target(rest)
        if fragment in {"scene", "room"}:
            return Request(Intent.SCENE)
        if fragment and fragment not in SCENE_TARGETS:
            return Request(Intent.DESCRIBE, fragment)
        return Request(Intent.DESCRIBE)

    return None


WAKE_ALIASES = (
    "hey vision",
    "hi vision",
    "okay vision",
    "ok vision",
    "hey vision assist",
    "hi vision assist",
    "hey assistant",
    "hi assistant",
    "okay assistant",
)


GREETING_WORDS = ("hi", "hey", "hello", "ok", "okay")
NAME_WORDS = ("vision", "assistant")

# ASR often clips the first syllable of an uncommon name ("vision" -> "shin",
# "sion") or adds one ("revision"). These fragments are only accepted next to a
# greeting, never on their own.
NAME_FRAGMENTS = ("sion", "shun", "shin", "shon", "vish", "vizh")
NAME_SUFFIXES = ("vision", "visio")
EXCLUDED_NAME_WORDS = ("television", "supervision")


def _looks_like_name(word: str, fragments: bool = True) -> bool:
    if _close_enough(word, NAME_WORDS):
        return True
    if not fragments:
        return False
    if word in EXCLUDED_NAME_WORDS:
        return False
    if word in NAME_FRAGMENTS:
        return True
    # "revision" / "provision": an inserted syllable before the name.
    return any(
        word.endswith(suffix) and len(word) <= len(suffix) + 2
        for suffix in NAME_SUFFIXES
    )


# Commands that may be answered without the wake phrase. Control commands
# ("stop", "mute", "help") stay behind the wake word: a television saying
# "stop" must not silence the path alerts.
HANDS_FREE_INTENTS = frozenset(
    {
        Intent.SCENE,
        Intent.CHECK,
        Intent.LOCATE,
        Intent.DESCRIBE,
        Intent.FIND,
        Intent.MOTION,
        Intent.ACTIVITY,
        Intent.SIGN,
        Intent.PLACE,
        Intent.ROUTE,
        Intent.CITY,
        Intent.SURFACE,
        Intent.LIGHT,
        Intent.GROUND,
        Intent.FLOOR,
    }
)


def hands_free_intent(text: str) -> bool:
    """Whether an utterance is safe to answer without the wake phrase."""
    return parse(text).intent in HANDS_FREE_INTENTS


def _word_distance(first: str, second: str) -> int:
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


def _close_enough(word: str, candidates: tuple[str, ...], limit: int = 1) -> bool:
    return any(_word_distance(word, candidate) <= limit for candidate in candidates)


# Only open-ended starters. Auxiliaries ("is", "can", "do") are handled by the
# CHECK intent; treating them as free-form questions made "vision is
# important" wake the assistant.
QUESTION_STARTERS = (
    "what",
    "where",
    "which",
    "who",
    "whose",
    "when",
    "why",
    "how",
    "tell",
    "show",
    "name",
    "count",
)


def looks_like_question(text: str) -> bool:
    """Whether an unrecognised utterance is worth sending to the VLM."""
    words = normalize(text).split()
    return bool(words) and words[0] in QUESTION_STARTERS


def strip_wake_word(text: str, wake_word: str | None = None) -> str | None:
    """Return the command after a wake phrase, ``""`` for wake-only, ``None``.

    Matching is deliberately tolerant, because the phrase arrives as ASR text:
    case/punctuation are ignored, and words may be off by one edit ("hey
    visions", "hi vison"). The custom wake phrase is matched exactly first;
    the built-in greeting/name pairs cover the rest.
    """
    spoken = normalize(text)
    if not spoken:
        return None

    phrases = [normalize(wake_word)] if wake_word else []
    phrases += [normalize(phrase) for phrase in WAKE_ALIASES]
    for phrase in sorted({p for p in phrases if p}, key=len, reverse=True):
        if spoken == phrase:
            return ""
        if spoken.startswith(phrase + " "):
            return spoken[len(phrase) :].strip()

    tokens = spoken.split()

    def result(remainder: str) -> str:
        # A wake with an unrecognised tail opens the listening window instead
        # of answering random background speech ("Vision is important"), but a
        # question about the picture goes through to the VLM fallback.
        if (
            remainder
            and parse(remainder).intent is Intent.UNKNOWN
            and not looks_like_question(remainder)
        ):
            return ""
        return remainder

    # "hey vision" / "hey visions" / "hello vison" / "ok assistant", optionally
    # followed by the request. Scan the whole utterance: with an alarm or echo
    # the ASR may prepend or duplicate words ("what is in front — hey vision,
    # what is in front of me").
    for index, token in enumerate(tokens):
        if not _close_enough(token, GREETING_WORDS):
            continue
        for name_index in range(index + 1, min(index + 3, len(tokens))):
            if _looks_like_name(tokens[name_index]):
                return result(" ".join(tokens[name_index + 1 :]).strip())

    # Loud alarms often swallow or mangle the greeting ("day vision", "a
    # vision"). If the name is within the first two words and the rest is a
    # recognised command, accept the wake.
    for name_index in range(min(2, len(tokens))):
        if not _looks_like_name(tokens[name_index], fragments=(name_index == 0)):
            continue
        remainder = " ".join(tokens[name_index + 1 :]).strip()
        if not remainder or parse(remainder).intent is not Intent.UNKNOWN:
            return remainder

    # Bare name first: "vision, what is in front of me" / "vision?".
    if _looks_like_name(tokens[0]):
        return result(" ".join(tokens[1:]).strip())
    if len(tokens) <= 4 and any(
        _looks_like_name(token, fragments=False) for token in tokens
    ):
        name_index = next(
            index
            for index, token in enumerate(tokens)
            if _looks_like_name(token, fragments=False)
        )
        return result(" ".join(tokens[name_index + 1 :]).strip())
    return None
