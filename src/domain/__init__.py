# Author: David Li, SISHK

"""Pure-python domain layer: types, distance, hazards, scene, intents, settings."""

from .asr_repair import Correction, RepairResult, repair_transcript
from .distance import (
    CameraModel,
    band_from_distance,
    band_from_ratio,
    calibrate_scale,
    pan_of,
    position_word,
    size_ratio,
    vertical_of,
)
from .harness import (
    Evidence,
    HarnessResult,
    HarnessSchema,
    HarnessStep,
    hint_kind,
    schema_for,
)
from .hazards import HazardMonitor
from .lexicon import canonical_object, clip_prompts, object_words
from .memory import ConversationMemory, Referent, Turn
from .intents import (
    Intent,
    Request,
    hands_free_intent,
    parse,
    strip_wake_word,
)
from .rooms import (
    ROOM_SPECS,
    asks_room_contents,
    is_room_check_question,
    room_check_kind,
    room_kind_from_phrase,
    room_label,
)
from .scene import describe_items, describe_scene, scene_items, speakable
from .settings import Settings
from .signs import SignKind, SignReading, answer_place, answer_sign, parse_sign_text
from .types import (
    Activity,
    AlertEvent,
    AlertStyle,
    Band,
    Box,
    Detection,
    FrameScene,
    Hazard,
    Motion,
    SceneItem,
    Track,
    Vertical,
    distance_speech,
)

__all__ = [
    "Activity",
    "AlertEvent",
    "AlertStyle",
    "Band",
    "Box",
    "CameraModel",
    "ConversationMemory",
    "Correction",
    "Detection",
    "Evidence",
    "FrameScene",
    "HarnessResult",
    "HarnessSchema",
    "HarnessStep",
    "Hazard",
    "HazardMonitor",
    "Motion",
    "Intent",
    "Referent",
    "RepairResult",
    "Request",
    "ROOM_SPECS",
    "SceneItem",
    "Settings",
    "SignKind",
    "SignReading",
    "Track",
    "Turn",
    "Vertical",
    "answer_place",
    "asks_room_contents",
    "answer_sign",
    "band_from_distance",
    "band_from_ratio",
    "calibrate_scale",
    "canonical_object",
    "clip_prompts",
    "describe_items",
    "distance_speech",
    "describe_scene",
    "hands_free_intent",
    "is_room_check_question",
    "hint_kind",
    "object_words",
    "pan_of",
    "parse",
    "parse_sign_text",
    "position_word",
    "repair_transcript",
    "room_check_kind",
    "room_kind_from_phrase",
    "room_label",
    "scene_items",
    "schema_for",
    "size_ratio",
    "strip_wake_word",
    "speakable",
    "vertical_of",
]
