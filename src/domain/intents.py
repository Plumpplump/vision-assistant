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
from .rooms import ROOM_SPECS, room_kind_from_phrase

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
    READ = "read"            # OCR-first: labels, dates, mail, menus, screens
    REASON = "reason"        # VLM reasoning: colour/state/what-is-on/stain
    ALARM = "alarm"          # "alarm on/off", "turn on alarm"
    WAKE = "wake"            # "wake up on/off", "turn on wake up"
    ALARM_STATUS = "alarm_status"  # "is alarm on/off?" -> yes/no
    WAKE_STATUS = "wake_status"    # "is wakeup on/off?" -> yes/no
    COUNT = "count"          # "how many people/cups are there?"
    TIME = "time"            # "what time is it?"
    BRIGHTNESS = "brightness"  # "is it bright/dark/dim here?"
    CROWD = "crowd"          # "is it crowded here?"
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
    "are there any cars coming",
    "are any cars coming",
    "is there a car coming",
    "is a car coming",
    "any cars coming",
    "is there a bus coming",
    "is a bus coming",
    "is traffic coming",
    "is a vehicle coming",
    "is something approaching",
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
    "what's that person doing",
    "what is the person doing",
    "what's the person doing",
    "what is he doing",
    "what's he doing",
    "what is she doing",
    "what's she doing",
    "what are they doing",
    "what is it doing",
    "what's it doing",
    "what is that doing",
    "what's that doing",
    "what is that man doing",
    "what's that man doing",
    "what is that woman doing",
    "what's that woman doing",
    "what is that child doing",
    "what is the man doing",
    "what's the man doing",
    "what is the woman doing",
    "what's the woman doing",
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
    ("cars", "car"),
    ("bus", "bus"),
    ("buses", "bus"),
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
    "is the sidewalk blocked",
    "is the pavement blocked",
    "is the walkway blocked",
    "is the path blocked",
    "what is blocking the sidewalk",
    "what's blocking the sidewalk",
    "what is blocking the pavement",
    "what's blocking the pavement",
    "what is blocking the walkway",
    "what's blocking the walkway",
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
    "can you describe",
    "could you describe",
    "would you describe",
    "will you describe",
    "please describe",
    "describe to me",
    "give me a description of",
    "give me the description of",
    "can you give me a description of",
    "could you give me a description of",
    "tell me about",
    "tell me more about",
    "tell me something about",
    "can you tell me about",
    "could you tell me about",
    "would you tell me about",
    "please tell me about",
    "what can you tell me about",
    "what can you say about",
    "how would you describe",
    "how could you describe",
    "how can you describe",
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
    "what does that sign say",
    "what does that sign read",
    "read that sign",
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
    "what place am i in",
    "what place are we in",
    "which place is this",
    "where am i",
    "where are we",
    "where am i right now",
    "where are we right now",
    "what is this room",
    "what room is this",
    "what's this room",
    "which room is this",
    "what room am i in",
    "what room are we in",
    "what kind of room am i in",
    "what kind of room are we in",
    "what sort of room am i in",
    "what type of room am i in",
    "which room am i in",
    "what kind of room is this",
    "what kind of place is this",
    "what type of room is this",
    "what sort of room is this",
    "what sort of place is this",
    "what kind of space is this",
    "what is this space",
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
    "is the walk signal on",
    "is the walk signal green",
    "is the walk sign on",
    "does the walk signal say walk",
    "walk signal",
)

GROUND_PHRASES = (
    "are there stairs",
    "is there a stairway",
    "is there a staircase",
    "any stairs ahead",
    "stairs ahead",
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
    "is this path clear",
    "is my path clear",
    "is the road clear",
    "is this road clear",
    "is the way clear",
    "is this way clear",
    "is there a slope",
    "is there a ramp",
    "is there a step down",
    "is there a step up",
    "what is the ground like",
    "describe the ground",
)

# ---------------------------------------------------------- reading & reasoning
# OCR-first questions. These cover product labels, dates, prices, mail, menus,
# bus route plates, address plates and appliance/screen text. The assistant
# runs PP-OCRv6-small first and only falls back to the VLM when no text was
# found. Explicit sign questions stay Intent.SIGN (and use the same OCR inside
# the sign harness).
READ_NOUNS = frozenset(
    {
        "label",
        "labels",
        "panel",
        "panels",
        "cover",
        "covers",
        "map",
        "maps",
        "package",
        "packet",
        "packaging",
        "box",
        "can",
        "bottle",
        "jar",
        "carton",
        "tin",
        "container",
        "product",
        "ingredients",
        "nutrition",
        "expiry",
        "expiration",
        "date",
        "mail",
        "letter",
        "bill",
        "invoice",
        "statement",
        "document",
        "receipt",
        "menu",
        "board",
        "address",
        "text",
        "card",
        "ticket",
        "passport",
        "form",
        "notice",
        "flyer",
        "brochure",
        "leaflet",
        "poster",
        "plate",
        "screen",
        "display",
        "monitor",
        "thermostat",
        "oven",
        "washing machine",
        "dishwasher",
        "cycle",
        "error",
        "message",
        "price",
        "cost",
    }
)

READ_PATTERNS = (
    # (category, phrases)
    ("expiry", ("expire", "expiry", "expiration", "best before", "use by", "best by", "out of date")),
    (
        "receipt",
        ("receipt", "how much is this", "how much does this cost", "what is this receipt"),
    ),
    ("price", ("how much", "what is the price", "what's the price", "price of", "cost of", "price tag")),
    (
        "instructions",
        (
            "cooking instructions",
            "heating instructions",
            "how do i cook",
            "how to cook",
            "how long do i microwave",
            "microwave instructions",
            "instructions on",
        ),
    ),
    ("mail", ("mail", "letter", "bill", "invoice", "statement", "document")),
    ("menu", ("menu", "menu board", "special board")),
    ("address", ("address", "where does this live")),
    (
        "route",
        (
            "bus route",
            "bus number",
            "what number is this bus",
            "which bus is this",
            "what bus is this",
            "route number",
            "bus stop plate",
            "does this train go to",
            "does this bus go to",
            "does this go to",
            "where does this train go",
            "where does this bus go",
            "what train is this",
            "which train is this",
        ),
    ),
    (
        "screen",
        (
            "what is wrong with the tv",
            "what is wrong with the television",
            "what is wrong with the screen",
            "what is wrong with the computer",
            "what is wrong with the monitor",
            "what does the screen say",
            "what does the display say",
            "what does the monitor say",
            "what does the thermostat say",
            "what temperature is the thermostat",
            "what temperature is the oven",
            "what temperature is the display",
            "what temperature does the",
            "which cycle is the washing machine",
            "which cycle is the dishwasher",
            "what cycle is the washing machine",
            "what cycle is the dishwasher",
            "what does the error",
            "what is the error",
            "error message",
            "pop up",
            "popup",
        ),
    ),
    (
        "label",
        (
            "what is this can",
            "what is this box",
            "what is this bottle",
            "what is this package",
            "what is this product",
            "what is in this can",
            "what is in this box",
            "what is in this bottle",
        ),
    ),
)

# Objects whose surface usually carries text. "What's on the cover?" and
# "what is on the label?" are OCR-first questions, unlike "what's on the table?"
# which asks the VLM about a scene. Sign questions stay in the sign harness.
READABLE_SURFACES = frozenset(
    {
        "cover",
        "covers",
        "label",
        "labels",
        "panel",
        "panels",
        "package",
        "packet",
        "box",
        "can",
        "bottle",
        "jar",
        "carton",
        "tin",
        "container",
        "card",
        "letter",
        "document",
        "paper",
        "menu",
        "board",
        "map",
        "maps",
    }
)
SCREEN_SURFACES = frozenset({"screen", "display", "monitor"})
ON_SURFACE = re.compile(
    r"^(?:what|which)(?:'s| is)\s+(?:written\s+|printed\s+|shown\s+)?on\s+"
    r"(?:the\s+|this\s+|that\s+|a\s+|an\s+|my\s+|your\s+)?(.+)$"
)

REASON_PHRASES = (
    "is this inside out",
    "is it inside out",
    "is this the front",
    "is this the back",
    "is this front",
    "is this back",
    "which side is the front",
    "which side is the back",
    "which side is front",
    "which side is back",
    "is there a stain",
    "is there any stain",
    "is there a stain on this",
    "does this have a stain",
    "does it have a stain",
    "is it stained",
    "is there a mark on",
    "is the stove off",
    "is the stove on",
    "is the oven off",
    "is the oven on",
    "is the iron off",
    "is the iron on",
    "is the stove turned off",
    "is the oven turned off",
    "is the iron turned off",
    "is the stove switched off",
    "is the oven switched off",
    "is the iron switched off",
    "is the washing machine on",
    "is the washing machine off",
    "is the dishwasher on",
    "is the door locked",
    "is the window locked",
    "are the doors locked",
    "are the windows locked",
    "is the door unlocked",
    "is the window unlocked",
    "is the door open",
    "is the door closed",
    "are the blinds open",
    "are the blinds closed",
    "are the curtains open",
    "are the curtains closed",
    "is the blind open",
    "is the blind closed",
    "is this a one way street",
    "is this a one way road",
    "is it a one way street",
    "where is the crosswalk",
    "where is the crossing",
    "where is the curb cut",
    "where is the kerb cut",
    "where is the kerb",
    "where is the curb",
    "is there a crosswalk",
    "is there a crossing",
    "is there a curb cut",
    "is there a kerb cut",
    "is there an empty seat",
    "is there a free seat",
    "is there an available seat",
    "is this seat empty",
    "is this seat taken",
    "where is an empty seat",
    "why is the sidewalk blocked",
    "why is the pavement blocked",
    "why is the walkway blocked",
    "why is the path blocked",
    "is that a wet floor",
    "is this a wet floor",
    "is there a wet floor",
    "is there a puddle",
    "is this a puddle",
    "is that a puddle",
    "is there ice",
    "is this ice",
    "is there an ice patch",
    "is it icy",
    "is this store open",
    "is the store open",
    "is this shop open",
    "is the shop open",
    "is the restaurant open",
    "is this store closed",
    "is the store closed",
    "is the shop closed",
    "what is this like",
    "what is it like",
    "what is that like",
    "what is something like",
    "what is on the table",
    "what is on the desk",
    "what is on the shelf",
    "what is on top",
    "what is on this",
    "what is on it",
    "what is on that",
    "what is inside",
    "what is in the box",
    "what is in this",
    "did i drop something",
    "did i drop anything",
    "is there something on the floor",
    "is there anything on the floor",
    "what is on the floor",
    "is that car waiting for me",
    "is the car waiting for me",
    "is that car waiting for me to cross",
    "is the car waiting for me to cross",
    "is that driver waving me across",
    "is the floor clean",
    "is this floor clean",
    "is the floor dirty",
    "are there any spills on the floor",
    "are there spills on the floor",
    "is there a spill on the floor",
    "is there any spill on the floor",
    "are there spills",
    "is there water on the floor",
    "is the floor wet",
    "is the floor dry",
)

# Other short question families.
TIME_PHRASES = (
    "what time is it",
    "what time is it now",
    "what is the time",
    "what's the time",
    "whats the time",
    "tell me the time",
    "do you have the time",
    "what is the current time",
    "what's the current time",
)

BRIGHTNESS_PHRASES = (
    "is it bright",
    "is it dark",
    "is it dim",
    "is it too dark",
    "is it too bright",
    "is it dark here",
    "is it dark in here",
    "is it bright here",
    "is it bright in here",
    "is it dim here",
    "is it dim in here",
    "is it dark outside",
    "is it bright outside",
    "is the room dark",
    "is the room bright",
    "is the room dim",
    "is this place dark",
    "is this place bright",
    "is the lighting good",
    "is the light good",
    "is it well lit",
    "is it poorly lit",
    "is there enough light",
    "how bright is it",
    "how dark is it",
)

CROWD_PHRASES = (
    "is it crowded",
    "is it crowded here",
    "is it very crowded",
    "is this place crowded",
    "is this place busy",
    "is this crowded",
    "is this area crowded",
    "is the place crowded",
    "is it busy",
    "is it busy here",
    "is there a crowd",
    "is there a crowd here",
    "are there many people",
    "are there many people here",
    "are there a lot of people",
    "is there a lot of people",
    "how crowded is it",
)

HOW_MANY = re.compile(r"^how many(?:\s+(.*))?$")
COUNT_TAILS = (
    "are there",
    "are here",
    "do you see",
    "did you see",
    "can you see",
    "can i see",
    "i can see",
    "are in front of me",
    "are around me",
    "are nearby",
    "are visible",
    "in front of me",
    "around me",
    "nearby",
    "can you count",
    "now",
    "again",
)
# "How many?" / "How many are there?" / "How many on the table?" / "How many of
# them?" carry no noun — the assistant resolves the last object discussed.
COUNT_REFERENCE = re.compile(
    r"^(?:"
    r"(?:of\s+)?(?:them|those|these|it)"
    r"|(?:are|is)(?:\s+there)?"
    r"|(?:are|is)?\s*(?:in|on|inside|around|near|at|under|behind|in front of|here|there)\b.*"
    r")$"
)
COUNT_COMMAND = re.compile(
    r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+)?"
    r"count(?:\s+(.*))?$"
)
HOLDING_QUESTION = re.compile(
    r"^(?:what|who)(?:'s| is| are)\s+(.+?)\s+holding$"
)

# "What objects are in the kitchen?" / "What are in the kitchen?" / "Name the
# things in the kitchen" ask for the contents of a place in the current frame.
# Keep "in front of me"/"around me" for SCENE and "on the table/label" for
# REASON/READ.
_PLACE_PREP = r"(?:in|inside|within|around)"
_OBJECT_PREP = r"(?:in|inside|within|around|on)"
_PLACE_GUARD = r"(?!front\b|me\b|us\b|here\b|there\b)"
_PLACE_ARTICLE = r"(?:the\s+|this\s+|that\s+|my\s+|a\s+|an\s+)?"
_ASK_LEAD = r"(?:(?:tell me|show me|can you tell me|do you know)\s+)?"
PLACE_CONTENT_PATTERNS = (
    # "What objects are on this table?", "What things are there in the room?"
    re.compile(
        rf"^{_ASK_LEAD}(?:what|which)\s+(?:objects?|things?|items?)\s+(?:are\s+)?"
        rf"(?:there\s+)?{_OBJECT_PREP}\s+{_PLACE_GUARD}{_PLACE_ARTICLE}(.+)$"
    ),
    # "What are in the kitchen?", "What is in this room?", "What's inside the fridge?"
    re.compile(
        rf"^{_ASK_LEAD}(?:what|which)(?:'s|s| is| are)\s+(?:there\s+)?"
        rf"{_PLACE_PREP}\s+{_PLACE_GUARD}{_PLACE_ARTICLE}(.+)$"
    ),
    # "What are the objects in this room?", "What are all the things here?",
    # "What are all the visible/distilled objects?" (ASR often inserts a
    # filler adjective before "objects").
    re.compile(
        rf"^{_ASK_LEAD}(?:what|which)\s+(?:are|is)\s+(?:all\s+)?(?:the\s+)?"
        r"(?:[a-z]+\s+){0,2}(?:objects?|things?|items?)"
        r"(?:\s+(?:here|there|around|in\s+.+|on\s+.+))?$"
    ),
    re.compile(
        rf"^{_ASK_LEAD}what\s+(?:can|do)\s+you\s+see\s+{_OBJECT_PREP}\s+"
        rf"{_PLACE_GUARD}{_PLACE_ARTICLE}(.+)$"
    ),
    re.compile(
        rf"^{_ASK_LEAD}(?:name|list)\s+(?:the\s+)?(?:objects?|things?|items?)\s+"
        rf"{_OBJECT_PREP}\s+{_PLACE_GUARD}{_PLACE_ARTICLE}(.+)$"
    ),
    re.compile(
        rf"^{_ASK_LEAD}(?:tell me about|describe)\s+(?:the\s+)?(?:objects?|things?|items?)\s+"
        rf"{_OBJECT_PREP}\s+{_PLACE_GUARD}{_PLACE_ARTICLE}(.+)$"
    ),
    # "What objects are here?", "What objects are there?", "What things are in this room?"
    re.compile(
        rf"^{_ASK_LEAD}(?:what|which)\s+(?:objects?|things?|items?)\s+"
        r"(?:(?:are|is)\s+)?(?:here|there|around|in this room|in this place|"
        r"in the room|in the kitchen|around here)?$"
    ),
    # "Can we see any objects here?", "Do you see any things in the room?"
    re.compile(
        r"^(?:can|could)\s+(?:we|you|i)\s+see\s+(?:any\s+)?"
        r"(?:objects?|things?|items?)(?:\s+.*)?$"
    ),
    re.compile(
        r"^(?:do|did)\s+you\s+see\s+(?:any\s+)?"
        r"(?:objects?|things?|items?)(?:\s+.*)?$"
    ),
    re.compile(
        r"^are\s+there\s+(?:any\s+)?(?:objects?|things?|items?)"
        r"(?:\s+(?:here|there|around|in\s+.+|on\s+.+))?$"
    ),
    # "What are these?", "What are those?" — list the visible objects.
    re.compile(r"^what\s+are\s+(?:these|those)$"),
    # "What is inside?", "What's in here?", "Tell me what is inside"
    re.compile(
        rf"^{_ASK_LEAD}(?:what|which)(?:'s|s| is| are)?\s+"
        r"(?:inside|in here)(?:\s+here)?$"
    ),
    # "What objects are inside?", "What things are in here?"
    re.compile(
        rf"^{_ASK_LEAD}(?:what|which)\s+(?:objects?|things?|items?)\s+"
        r"(?:are\s+)?(?:inside|in here)$"
    ),
    # "What can you see inside?", "What do you see in here?"
    re.compile(
        rf"^{_ASK_LEAD}what\s+(?:can|do|could)\s+(?:you|we|i)\s+see\s+"
        r"(?:inside|in here)$"
    ),
    # "Name the objects here", "List the things inside"
    re.compile(
        rf"^{_ASK_LEAD}(?:name|list)\s+(?:the\s+)?"
        r"(?:objects?|things?|items?)\s+(?:here|inside|in here)$"
    ),
)

# "What on the table?", "What is on the table?", "Tell me what is on the desk?"
ON_PLACE_QUESTION = re.compile(
    r"^(?:(?:tell me|show me|can you tell me|do you know)\s+)?"
    r"(?:what|which)(?:'s| is| are)?\s+(?:there\s+)?"
    r"(?:on|on top of|inside)\s+"
    r"(?!front\b|me\b|us\b|here\b|there\b)"
    r"(?:the\s+|this\s+|that\s+|my\s+|a\s+|an\s+)?(.+)$"
)


# "Am I in the bathroom?", "Is this room a kitchen?", "Does this look like a toilet?"
ROOM_CHECK_PATTERNS = (
    re.compile(r"^(?:am i|are we) (?:in|inside) (?:a |an |the )?(.+)$"),
    re.compile(r"^is this (?:place |room )?(?:a |an |the )?(.+)$"),
    re.compile(r"^is (?:the|this) (?:place|room) (?:a |an |the )?(.+)$"),
    re.compile(r"^(?:does|do) (?:this|it) look like (?:a |an |the )?(.+)$"),
    re.compile(r"^is this (?:supposed to be|meant to be) (?:a |an |the )?(.+)$"),
)


def _parse_room_check(spoken: str) -> Request | None:
    for pattern in ROOM_CHECK_PATTERNS:
        match = pattern.match(spoken)
        if match is None:
            continue
        fragment = match.group(1).strip()
        if room_kind_from_phrase(fragment) is not None:
            return Request(Intent.CHECK, target=fragment)
    return None


def _parse_place_contents(spoken: str) -> Request | None:
    for pattern in PLACE_CONTENT_PATTERNS:
        if pattern.match(spoken) is not None:
            return Request(Intent.DESCRIBE)
    return None


def asks_place_contents(text: str) -> bool:
    """Whether the utterance asks what is in/inside a place (full-frame VLM)."""
    spoken = _strip_leadins(normalize(text))
    return _parse_place_contents(spoken) is not None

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
    for separator in (
        " on the ",
        " on my ",
        " on this ",
        " in the ",
        " in my ",
        " in this ",
        " inside the ",
        " inside ",
        " under the ",
        " behind the ",
        " near ",
        " at ",
    ):
        if separator in target:
            target = target.split(separator)[0]
    # "what does the cup look like" leaves "cup look like" behind.
    for tail in (" look like", " looks like", " be like"):
        if target.endswith(tail):
            target = target[: -len(tail)].strip()
    for tail in (" is", " are", " now", " again"):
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


def _parse_read(spoken: str) -> Request | None:
    """OCR-first reading requests (labels, dates, mail, menus, screens)."""
    if _contains(spoken, ROOM_PHRASES) is not None:
        return None
    words = set(spoken.split())
    for category, phrases in READ_PATTERNS:
        if _contains(spoken, phrases) is not None:
            return Request(Intent.READ, target=category)

    surface_match = ON_SURFACE.search(spoken)
    if surface_match is not None:
        rest_words = set(surface_match.group(1).split())
        if rest_words & READABLE_SURFACES:
            return Request(Intent.READ, target="label")
        if rest_words & SCREEN_SURFACES:
            return Request(Intent.READ, target="screen")

    has_read_verb = spoken.startswith("read ") or any(
        phrase in spoken
        for phrase in (
            "what does this",
            "what does the",
            "what does it",
            "what is written",
            "what's written",
            "what is printed",
            "what's printed",
            "tell me what",
            "what text",
        )
    )
    read_noun = bool(words & READ_NOUNS) or any(
        noun in spoken for noun in ("washing machine", "bus stop plate")
    )
    if has_read_verb and read_noun:
        # Explicit sign requests that contain "board" still belong to the
        # sign harness unless they name a reading object such as menu/label.
        return Request(Intent.READ, target="label")
    if spoken.startswith("read ") and not any(
        word in words
        for word in ("sign", "signs", "exit", "entrance", "station", "mtr", "bus")
    ):
        return Request(Intent.READ, target="label")
    return None


SPATIAL_QUESTION = re.compile(
    r"^(?:what|who)(?:'s| is)\s+"
    r"(?:"
    r"behind|next to|beside|under|below|underneath|above|over|"
    r"around|across from|to the left of|to the right of|"
    r"on the left of|on the right of|in front of|near"
    r")\b"
)
SPATIAL_EXCLUDE = re.compile(
    r"^(?:what|who)(?:'s| is)\s+(?:in front of|around|near)\s+(?:me|us|you|here)\b"
)


LIKE_QUESTION_PATTERNS = (
    # what's X look like / what is X look like (colloquial) — before "X like"
    re.compile(r"^(?:what|how)(?:'s| is| are)\s+(.+?)\s+look like$"),
    # what does X look like / what do X look like
    re.compile(r"^what\s+(?:does|do)\s+(.+?)\s+look like$"),
    # how does X look / how do X look (optional "like")
    re.compile(r"^how\s+(?:does|do)\s+(.+?)\s+look(?: like)?$"),
    # what is X like / what's X like / how is X like
    re.compile(r"^(?:what|how)(?:'s| is| are)\s+(.+?)\s+like$"),
    # how would/could/can you describe X
    re.compile(
        r"^how\s+(?:would|could|can|should|will)\s+you\s+describe\s+(.+)$"
    ),
    # tell me what X is like / tell me what X are like
    re.compile(r"^tell me what\s+(.+?)\s+(?:is|are)\s+like$"),
    # give me a description of X
    re.compile(
        r"^(?:(?:can|could|would|will)\s+you\s+)?give me "
        r"(?:a|the)?\s*description of\s+(.+)$"
    ),
    # what can you say about X / tell me something about X
    re.compile(r"^what\s+can\s+you\s+(?:say|tell me)\s+about\s+(.+)$"),
    re.compile(r"^tell me something about\s+(.+)$"),
    re.compile(r"^what\s+do\s+you\s+think\s+(?:of|about)\s+(.+)$"),
)
GENERIC_HOW_PATTERN = re.compile(
    r"^(?:how's|how is|how are)\s+(.+)$"
)
GENERIC_HOW_EXCLUDE = frozenset(
    {
        "far",
        "big",
        "many",
        "much",
        "old",
        "tall",
        "wide",
        "long",
        "high",
        "low",
        "heavy",
        "close",
        "near",
        "you",
        "we",
        "they",
        "things",
        "going",
    }
)
PERSON_PRONOUNS = frozenset({"he", "him", "she", "her", "they", "them"})


def _describe_request(fragment: str) -> Request:
    fragment = _clean_target(fragment)
    if not fragment:
        return Request(Intent.DESCRIBE)
    if fragment in PRONOUNS:
        return Request(Intent.DESCRIBE, None, reference=fragment)
    if fragment in PERSON_PRONOUNS or fragment in {
        "person",
        "man",
        "woman",
        "child",
        "guy",
        "lady",
        "the person",
        "that person",
        "this person",
    }:
        return Request(Intent.DESCRIBE, "person")
    if fragment in SCENE_TARGETS or fragment in {"something", "anything"}:
        return Request(Intent.DESCRIBE)
    return Request(Intent.DESCRIBE, fragment)


def _parse_like(spoken: str) -> Request | None:
    """Equivalent phrasings for 'describe X' / 'what is X like?'."""
    for pattern in LIKE_QUESTION_PATTERNS:
        match = pattern.match(spoken)
        if match is None:
            continue
        return _describe_request(match.group(1))
    # "How's the book shelf?" is a description question only when the subject
    # is a known object/person; "How's the traffic in Central" must stay
    # unparsed rather than becoming a bogus DESCRIBE target.
    match = GENERIC_HOW_PATTERN.match(spoken)
    if match is not None:
        fragment = _clean_target(match.group(1))
        if fragment:
            first = fragment.split()[0]
            if first in GENERIC_HOW_EXCLUDE:
                return None
            if fragment in PRONOUNS or fragment in PERSON_PRONOUNS:
                return _describe_request(fragment)
            canonical = canonical_object(fragment)
            if canonical in object_words() or fragment in {
                "person",
                "man",
                "woman",
                "child",
                "guy",
                "lady",
                "something",
                "anything",
            }:
                return _describe_request(fragment)
    return None


def _parse_count(spoken: str) -> Request | None:
    """Count a named object, or a bare follow-up like "How many?".

    A bare count has no target: the assistant resolves it from conversation
    memory (the cup just asked about, or the last count target).
    """
    command = COUNT_COMMAND.match(spoken)
    if command is not None:
        rest = (command.group(1) or "").strip()
        if rest.startswith("how many"):
            nested = _parse_count(rest)
            if nested is not None:
                return nested
            return Request(Intent.COUNT, reference="it")
        if not rest or rest in {"them", "it", "those", "these", "again", "now"}:
            return Request(Intent.COUNT, reference="it")
        if re.match(r"^(?:them|it|those|these)\b", rest):
            return Request(Intent.COUNT, reference="it")
        target = _clean_target(rest)
        if not target:
            return Request(Intent.COUNT, reference="it")
        return Request(Intent.COUNT, target=target)

    match = HOW_MANY.match(spoken)
    if match is None:
        return None
    rest = (match.group(1) or "").strip()
    if not rest:
        return Request(Intent.COUNT, reference="it")
    if COUNT_REFERENCE.match(rest):
        return Request(Intent.COUNT, reference="it")

    stripped = rest
    changed = True
    while changed and stripped:
        changed = False
        for tail in COUNT_TAILS:
            if stripped == tail:
                return Request(Intent.COUNT, reference="it")
            if stripped.endswith(" " + tail):
                stripped = stripped[: -(len(tail) + 1)].strip()
                changed = True
                break
        if stripped in {"of them", "of those", "of these", "of it"}:
            return Request(Intent.COUNT, reference="it")
    if not stripped or COUNT_REFERENCE.match(stripped):
        return Request(Intent.COUNT, reference="it")
    target = _clean_target(stripped)
    if not target or target in {
        "are",
        "is",
        "do",
        "did",
        "can",
        "could",
        "you",
        "there",
        "them",
        "those",
        "these",
        "it",
    }:
        return Request(Intent.COUNT, reference="it")
    return Request(Intent.COUNT, target=target)


def _parse_misc_questions(spoken: str) -> Request | None:
    if _contains(spoken, TIME_PHRASES) is not None:
        return Request(Intent.TIME)
    if _contains(spoken, BRIGHTNESS_PHRASES) is not None:
        return Request(Intent.BRIGHTNESS)
    if _contains(spoken, CROWD_PHRASES) is not None:
        return Request(Intent.CROWD)
    return None


def _parse_reason(spoken: str) -> Request | None:
    """Visual reasoning questions that need the VLM, not just a label."""
    if _contains(spoken, ROOM_PHRASES) is not None:
        return None
    if _contains(spoken, REASON_PHRASES) is not None:
        return Request(Intent.REASON)
    if HOLDING_QUESTION.match(spoken) is not None:
        return Request(Intent.REASON)
    if ON_PLACE_QUESTION.match(spoken) is not None:
        return Request(Intent.REASON)
    # Spatial questions about an object ("what's behind this person?",
    # "what is next to the sofa?") go to the VLM on the whole frame. Keep
    # "what's in front of me?" as SCENE via the exclusion below.
    if (
        SPATIAL_QUESTION.search(spoken) is not None
        and SPATIAL_EXCLUDE.search(spoken) is None
    ):
        return Request(Intent.REASON)
    # Follow-up questions such as "what else is behind the person?" or
    # "what else is on the table?" are visual reasoning too. Leave sign/place
    # phrasing to the sign harness.
    if spoken.startswith(("what else", "anything else")) and not any(
        word in spoken
        for word in ("sign", "signs", "exit", "exits", "bus", "station", "mtr")
    ):
        return Request(Intent.REASON)
    return None


_ALARM_NOUN = (
    r"(?:the\s+)?(?:path\s+)?(?:alarms?|alerts?|alert\s+sounds?|"
    r"warning\s+sounds?|beeps?)"
)
_WAKE_NOUN = (
    r"(?:the\s+)?(?:wake(?:\s*up)?|wake\s+word|wake\s+phrase|"
    r"always[\s-]+listen(?:ing)?|listening)"
)
_STATUS_PATTERNS = (
    (
        re.compile(
            rf"^(?:is|are)\s+{_ALARM_NOUN}\s+(?:currently\s+)?"
            r"(?:turned\s+|switched\s+)?(on|off)$"
        ),
        Intent.ALARM_STATUS,
    ),
    (
        re.compile(
            rf"^(?:is|are)\s+{_WAKE_NOUN}\s+(?:currently\s+)?"
            r"(?:turned\s+|switched\s+)?(on|off)$"
        ),
        Intent.WAKE_STATUS,
    ),
)
_TOGGLE_PATTERNS = (
    (
        re.compile(
            rf"^(?:turn|switch|power)\s+(on|off)\s+{_ALARM_NOUN}$"
        ),
        Intent.ALARM,
    ),
    (
        re.compile(
            rf"^(?:turn|switch|power)\s+{_ALARM_NOUN}\s+(on|off)$"
        ),
        Intent.ALARM,
    ),
    (
        re.compile(rf"^{_ALARM_NOUN}\s+(on|off)$"),
        Intent.ALARM,
    ),
    (
        re.compile(
            rf"^(enable|disable|activate|deactivate)\s+{_ALARM_NOUN}$"
        ),
        Intent.ALARM,
    ),
    (
        re.compile(
            rf"^(?:turn|switch|power)\s+(on|off)\s+{_WAKE_NOUN}$"
        ),
        Intent.WAKE,
    ),
    (
        re.compile(
            rf"^(?:turn|switch|power)\s+{_WAKE_NOUN}\s+(on|off)$"
        ),
        Intent.WAKE,
    ),
    (
        re.compile(rf"^{_WAKE_NOUN}\s+(on|off)$"),
        Intent.WAKE,
    ),
    (
        re.compile(
            rf"^(enable|disable|activate|deactivate)\s+{_WAKE_NOUN}$"
        ),
        Intent.WAKE,
    ),
)
_ON_WORDS = frozenset({"on", "enable", "activate"})
_OFF_WORDS = frozenset({"off", "disable", "deactivate"})


def _parse_toggle(spoken: str) -> Request | None:
    """Voice switches and yes/no status questions for alarms and wake."""
    for pattern, intent in _STATUS_PATTERNS:
        match = pattern.match(spoken)
        if match is None:
            continue
        state = match.group(1)
        target = "on" if state in _ON_WORDS else "off"
        return Request(intent, target=target)
    for pattern, intent in _TOGGLE_PATTERNS:
        match = pattern.match(spoken)
        if match is None:
            continue
        state = match.group(1)
        target = "on" if state in _ON_WORDS else "off"
        return Request(intent, target=target)
    return None


def _parse_pet_check(spoken: str) -> Request | None:
    """'Is the dog in the room?' is a normal object CHECK."""
    words = spoken.split()
    if len(words) >= 3 and words[0] in {"is", "are"} and words[1] in {"the", "my", "a"}:
        animal = words[2]
        if animal in {"dog", "cat", "puppy", "kitten"}:
            target = {
                "puppy": "dog",
                "kitten": "cat",
            }.get(animal, animal)
            if not any(
                verb in words
                for verb in ("doing", "walking", "standing", "sitting", "lying")
            ):
                return Request(Intent.CHECK, target=target)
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
    reference = next(
        (
            word
            for word in spoken.split()
            if word in PERSON_PRONOUNS or word == "it"
        ),
        None,
    )
    return Request(Intent.ACTIVITY, target="person", reference=reference)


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

    toggle_request = _parse_toggle(spoken)
    if toggle_request is not None:
        return toggle_request

    like_request = _parse_like(spoken)
    if like_request is not None:
        return like_request

    count_request = _parse_count(spoken)
    if count_request is not None:
        return count_request

    place_contents_request = _parse_place_contents(spoken)
    if place_contents_request is not None:
        return place_contents_request

    misc_request = _parse_misc_questions(spoken)
    if misc_request is not None:
        return misc_request

    read_request = _parse_read(spoken)
    if read_request is not None:
        return read_request

    reason_request = _parse_reason(spoken)
    if reason_request is not None:
        return reason_request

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

    pet_request = _parse_pet_check(spoken)
    if pet_request is not None:
        return pet_request

    for pattern in (
        re.compile(r"^where did (?:my|the|a|an) (.+?) go$"),
        re.compile(r"^where did i (?:put|leave|drop) (?:my|the|a|an) (.+)$"),
    ):
        match = pattern.search(spoken)
        if match is not None:
            target = _clean_target(match.group(1))
            if target:
                return Request(Intent.LOCATE, target)

    room_check_request = _parse_room_check(spoken)
    if room_check_request is not None:
        return room_check_request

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
        if target in PRONOUNS or target in PERSON_PRONOUNS:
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
        ("what is it", "it"),
        ("what's it", "it"),
        ("what does it look like", "it"),
        ("what does that look like", "that"),
        ("how does it look", "it"),
    ):
        if spoken == phrase:
            return Request(Intent.DESCRIBE, None, reference=reference)

    for prefix in DESCRIBE_PREFIXES:
        if spoken.startswith(prefix):
            fragment = _clean_target(spoken[len(prefix):])
            if fragment in PRONOUNS or fragment in PERSON_PRONOUNS:
                return Request(Intent.DESCRIBE, None, reference=fragment)
            if fragment == "scene":
                return Request(Intent.SCENE)
            if fragment == "room":
                return Request(Intent.DESCRIBE)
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
        if fragment == "scene":
            return Request(Intent.SCENE)
        if fragment == "room":
            return Request(Intent.DESCRIBE)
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
        Intent.READ,
        Intent.REASON,
        Intent.ALARM,
        Intent.WAKE,
        Intent.ALARM_STATUS,
        Intent.WAKE_STATUS,
        Intent.COUNT,
        Intent.TIME,
        Intent.BRIGHTNESS,
        Intent.CROWD,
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
