# Author: David Li, SISHK

"""OCR-first reading, VLM reasoning and the wider blind-user question set."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from adapters.capture.base import Frame
from adapters.detection import YoloDetector
from adapters.models.fake import FakeDescriber
from adapters.ocr import create_text_reader
from domain.intents import Intent, hands_free_intent, parse
from domain.ocr import (
    TextLine,
    answer_read_question,
    join_text,
    parse_bus_routes,
    parse_expiry_text,
    parse_price_text,
)


############################################################ intent coverage


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("what does this mail say", Intent.READ),
        ("when does this expire", Intent.READ),
        ("what are the cooking instructions on this", Intent.READ),
        ("how much is this", Intent.READ),
        ("what is this receipt for", Intent.READ),
        ("what does the menu board say", Intent.READ),
        ("what is this address", Intent.READ),
        ("what number is this bus", Intent.READ),
        ("does this train go to Central", Intent.READ),
        ("what does this label say", Intent.READ),
        ("what does the label say", Intent.READ),
        ("what does the panel say", Intent.READ),
        ("what's on the cover", Intent.READ),
        ("what is on the label", Intent.READ),
        ("what is on this panel", Intent.READ),
        ("who is this letter from", Intent.READ),
        ("what temperature is the thermostat set to", Intent.READ),
        ("which cycle is the washing machine on", Intent.READ),
        ("what is wrong with the tv", Intent.READ),
        ("what is this can", Intent.READ),
        ("is the stove off", Intent.REASON),
        ("is the door locked", Intent.REASON),
        ("are the blinds open", Intent.REASON),
        ("is this inside out", Intent.REASON),
        ("which side is the front", Intent.REASON),
        ("is there a stain on this", Intent.REASON),
        ("is this a one way street", Intent.REASON),
        ("where is the crosswalk", Intent.REASON),
        ("is there an empty seat", Intent.REASON),
        ("why is the sidewalk blocked", Intent.REASON),
        ("is that a wet floor", Intent.REASON),
        ("is this store open", Intent.REASON),
        ("what is on the table", Intent.REASON),
        ("what's on the desk", Intent.REASON),
        ("what's behind this person", Intent.REASON),
        ("what else are behind the person", Intent.REASON),
        ("what else is on the table", Intent.REASON),
        ("what else can you see", Intent.REASON),
        ("who is next to the sofa", Intent.REASON),
        ("what is under the table", Intent.REASON),
        ("what's above the door", Intent.REASON),
        ("is that car waiting for me to cross", Intent.REASON),
    ],
)
def test_new_question_intents(text, intent):
    assert parse(text).intent is intent
    assert hands_free_intent(text) is True


@pytest.mark.parametrize(
    ("text", "intent", "target"),
    [
        ("is the dog in the room", Intent.CHECK, "dog"),
        ("is the cat here", Intent.CHECK, "cat"),
        ("where did my keys go", Intent.LOCATE, "keys"),
        ("are there any cars coming", Intent.MOTION, "car"),
        ("is the walk signal on", Intent.LIGHT, None),
        ("is the sidewalk blocked", Intent.SCENE, None),
        ("are there stairs here", Intent.GROUND, None),
        ("what does that sign say", Intent.SIGN, "sign"),
        ("tell me about the sofa", Intent.DESCRIBE, "sofa"),
        ("can you describe the book shelf", Intent.DESCRIBE, "book shelf"),
        ("could you describe the bookshelf", Intent.DESCRIBE, "bookshelf"),
        ("what is it", Intent.DESCRIBE, None),
        ("what's it", Intent.DESCRIBE, None),
        ("what's he doing", Intent.ACTIVITY, "person"),
        ("what is he doing", Intent.ACTIVITY, "person"),
        ("what is he like", Intent.DESCRIBE, "person"),
        ("what's the book shelf like", Intent.DESCRIBE, "book shelf"),
        ("what is the book shop like", Intent.DESCRIBE, "book shop"),
        ("how does the book shelf look", Intent.DESCRIBE, "book shelf"),
        ("what does he look like", Intent.DESCRIBE, "person"),
        ("how does he look", Intent.DESCRIBE, "person"),
        ("what's the book shelf look like", Intent.DESCRIBE, "book shelf"),
        (
            "how would you describe the book shelf",
            Intent.DESCRIBE,
            "book shelf",
        ),
        (
            "tell me what the book shelf is like",
            Intent.DESCRIBE,
            "book shelf",
        ),
        (
            "give me a description of the book shelf",
            Intent.DESCRIBE,
            "book shelf",
        ),
        (
            "what can you say about the book shelf",
            Intent.DESCRIBE,
            "book shelf",
        ),
        (
            "tell me something about the book shop",
            Intent.DESCRIBE,
            "book shop",
        ),
        ("how's the book shelf", Intent.DESCRIBE, "book shelf"),
    ],
)
def test_existing_paths_cover_outdoor_and_home_questions(text, intent, target):
    request = parse(text)
    assert request.intent is intent
    assert request.target == target


def test_scene_questions_about_me_stay_scene():
    assert parse("what's in front of me").intent is Intent.SCENE
    assert parse("what's around me").intent is Intent.SCENE
    assert parse("what's near me").intent is Intent.SCENE


def test_what_is_it_is_a_hands_free_describe_with_pronoun():
    request = parse("what is it")
    assert request.intent is Intent.DESCRIBE
    assert request.reference == "it"
    assert hands_free_intent("what is it") is True
    assert parse("what's it").intent is Intent.DESCRIBE


@pytest.mark.parametrize(
    ("text", "intent", "target"),
    [
        ("alarm on", Intent.ALARM, "on"),
        ("alarm off", Intent.ALARM, "off"),
        ("turn on alarm", Intent.ALARM, "on"),
        ("turn off the alarm", Intent.ALARM, "off"),
        ("turn the alarm on", Intent.ALARM, "on"),
        ("switch off alarm", Intent.ALARM, "off"),
        ("enable alerts", Intent.ALARM, "on"),
        ("disable path alerts", Intent.ALARM, "off"),
        ("wake up on", Intent.WAKE, "on"),
        ("wake up off", Intent.WAKE, "off"),
        ("wakeup on", Intent.WAKE, "on"),
        ("turn on wake up", Intent.WAKE, "on"),
        ("turn off wakeup", Intent.WAKE, "off"),
        ("turn wake phrase off", Intent.WAKE, "off"),
        ("switch on wake word", Intent.WAKE, "on"),
        ("enable always listen", Intent.WAKE, "on"),
        ("is alarm on", Intent.ALARM_STATUS, "on"),
        ("is the alarm off", Intent.ALARM_STATUS, "off"),
        ("are alerts on", Intent.ALARM_STATUS, "on"),
        ("is wake up on", Intent.WAKE_STATUS, "on"),
        ("is wakeup off", Intent.WAKE_STATUS, "off"),
        ("is the wake phrase on", Intent.WAKE_STATUS, "on"),
        ("is always listening off", Intent.WAKE_STATUS, "off"),
    ],
)
def test_alarm_and_wake_toggles_and_status_queries(text, intent, target):
    request = parse(text)
    assert request.intent is intent
    assert request.target == target
    assert hands_free_intent(text) is True


def test_default_alarm_is_off_and_wake_listening_is_on_hands_free():
    from domain.settings import Settings

    settings = Settings()
    assert settings.alerts_enabled is False
    assert settings.wake_enabled is True
    assert settings.hands_free is True


def test_old_default_silent_settings_migrate_to_listening(tmp_path):
    from domain.settings import Settings

    path = tmp_path / "settings.json"
    path.write_text(
        '{"wake_enabled": false, "hands_free": true, "alerts_enabled": false}',
        encoding="utf-8",
    )
    loaded = Settings.load(path)
    assert loaded.wake_enabled is True
    assert loaded.hands_free is True
    assert loaded.alerts_enabled is False


def test_read_questions_do_not_steal_existing_sign_or_room_intents():
    assert parse("what does the sign say").intent is Intent.SIGN
    assert parse("what does this read").intent is Intent.SIGN
    assert parse("what is in this room").intent is Intent.DESCRIBE
    assert parse("what is this picture").intent is Intent.DESCRIBE
    assert parse("what colour is the cup").intent is Intent.DESCRIBE


############################################################ OCR helpers


def test_ocr_text_answers_dates_prices_and_routes():
    expiry = answer_read_question(
        "when does this expire",
        [TextLine("BEST BEFORE 12/2027", 0.95), TextLine("MILK", 0.9)],
        "expiry",
    )
    assert "12/2027" in expiry
    price = answer_read_question(
        "how much is this",
        [TextLine("TOTAL HK$ 24.50", 0.93)],
        "price",
    )
    assert "24.50" in price
    route = answer_read_question(
        "what number is this bus",
        [TextLine("KMB route 968 and 1A", 0.91)],
        "route",
    )
    assert "968" in route or "1A" in route
    assert set(parse_bus_routes("KMB route 968 and 1A stop")[:2]) == {"968", "1A"}


def test_ocr_parsers():
    assert parse_expiry_text("USE BY 2027-01-15") == "USE BY 2027-01-15"
    assert parse_price_text("TOTAL: $12.50") == "$12.50"
    assert parse_price_text("no price here") is None


def test_ocr_filters_noise_but_keeps_confident_exit_letters():
    lines = [
        TextLine("出", 0.99),
        TextLine("A", 0.96),
        TextLine(".", 0.99),
        TextLine("noise", 0.2),
        TextLine("EXIT", 0.99),
        TextLine("EXIT", 0.95),
    ]
    assert join_text(lines) == "A EXIT"


def test_bundled_ppocr_v6_small_reads_the_exit_sign():
    reader = create_text_reader("auto")
    if not reader.available():
        pytest.skip(reader.error or "PP-OCRv6-small unavailable")
    from pathlib import Path

    import cv2

    path = Path("sample_photos/mtr/exit/images.jpeg")
    if not path.is_file():
        pytest.skip("sample photo missing")
    image = cv2.imread(str(path))
    lines = reader.read(image)
    text = join_text(lines).upper()
    assert "EXIT" in text
    assert "NEW JADE GARDENS" in text


def test_yolo26_detector_reports_the_new_model():
    detector = YoloDetector()
    if detector.error:
        pytest.skip(detector.error)
    assert detector.name == "yolo26n"
    assert len(detector.labels) == 80
    assert detector.labels[41] == "cup"


############################################################ assistant


class StubDetector:
    name = "stub"
    error = None

    def __init__(self):
        self.confidence = 0.5

    def load(self):
        return None

    def detect(self, image):
        return []


class ZoomDetector(StubDetector):
    """Stub detector with a request-time zoomed/tiled pass."""

    def __init__(self, detections=None):
        super().__init__()
        self.extra = list(detections or [])
        self.tiled_calls = []

    def detect_tiled(self, image, **kwargs):
        self.tiled_calls.append(dict(kwargs))
        return list(self.extra)


class NoClip:
    name = "no-clip"
    error = "missing"

    def available(self):
        return False


class AgreeClip:
    name = "agree-clip"
    error = None

    def available(self):
        return True

    def embed_text(self, target):
        return np.ones(4, dtype=np.float32)

    def score(self, image, embedding):
        return 0.9

    def best_strip(self, image, embedding):
        return ("ahead", 0.9)


class StubRoomClassifier:
    name = "stub-room-classifier"

    def __init__(self, match=None):
        self.match = match
        self.calls = 0

    def classify(self, image, clip, gallery=None):
        self.calls += 1
        return self.match


class StubSource:
    name = "stub"
    error = None

    def start(self):
        return None

    def stop(self):
        return None

    def latest(self):
        return None


class FakeTextReader:
    name = "fake-ocr"
    error = None

    def __init__(self, lines):
        self.lines = lines

    def available(self):
        return True

    def read(self, image):
        return list(self.lines)


class StubDescriber:
    name = "stub-vlm"
    error = None

    def __init__(self, answer="A white cup on the table."):
        self.answer = answer
        self.requests = []

    def load(self):
        return None

    def describe(self, request):
        self.requests.append(request)
        return self.answer


def build_assistant(describer=None, text_reader=None, detector=None, clip=None):
    from adapters.speech import PassthroughSegmenter
    from app.assistant import Assistant
    from domain import Settings

    assistant = Assistant(
        settings=Settings(),
        source=StubSource(),
        detector=detector if detector is not None else StubDetector(),
        describer=describer or FakeDescriber(),
        asr=type(
            "Asr",
            (),
            {"name": "stub", "error": None, "load": lambda self: None},
        )(),
        microphone=type(
            "Mic",
            (),
            {
                "name": "stub",
                "error": None,
                "available": lambda self: False,
                "record": lambda self, *a, **k: None,
            },
        )(),
        segmenter=PassthroughSegmenter(),
        clip=clip if clip is not None else NoClip(),
    )
    if text_reader is not None:
        assistant.text_reader = text_reader
        assistant.harness.text_reader = text_reader
    assistant.last_frame = Frame(
        jpeg=b"",
        width=640,
        height=480,
        timestamp=0.0,
        fps=12.0,
        image=np.zeros((480, 640, 3), dtype=np.uint8),
    )
    return assistant


def test_reading_a_label_uses_ocr_before_the_vlm():
    describer = StubDescriber("should not be called")
    assistant = build_assistant(
        describer=describer,
        text_reader=FakeTextReader([TextLine("BEST BEFORE 12/2027", 0.96)]),
    )
    reply = asyncio.run(assistant.ask("when does this expire"))
    assert "12/2027" in reply
    assert describer.requests == []


def test_reading_falls_back_to_the_vlm_when_ocr_finds_nothing():
    describer = StubDescriber("The display reads 180 degrees.")
    assistant = build_assistant(
        describer=describer,
        text_reader=FakeTextReader([]),
    )
    reply = asyncio.run(assistant.ask("what temperature is the oven set to"))
    assert "180" in reply
    assert len(describer.requests) == 1
    assert "temperature" in describer.requests[0].question


@pytest.mark.parametrize(
    ("question", "text", "expected"),
    [
        ("what's on the cover", "THE ADVENTURES OF TOM SAWYER", "TOM SAWYER"),
        ("what is on the label", "INGREDIENTS: SUGAR, MILK", "INGREDIENTS"),
        ("what does the label say", "KEEP REFRIGERATED", "REFRIGERATED"),
        ("what does the panel say", "Platform 2", "Platform 2"),
        ("who is this letter from", "FROM: ALICE SMITH", "ALICE"),
    ],
)
def test_label_cover_panel_questions_use_ocr_before_vlm(
    question, text, expected
):
    describer = StubDescriber("should not be called")
    assistant = build_assistant(
        describer=describer,
        text_reader=FakeTextReader([TextLine(text, 0.96)]),
    )
    reply = asyncio.run(assistant.ask(question))
    assert expected in reply
    assert describer.requests == []


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("Who is in front of me?", Intent.SCENE),
        ("What's nearby", Intent.SCENE),
        ("Who's nearby", Intent.SCENE),
        ("Describe him", Intent.DESCRIBE),
        ("Describe her", Intent.DESCRIBE),
        ("Tell me about it", Intent.DESCRIBE),
        ("What is him like", Intent.DESCRIBE),
        ("What is her like", Intent.DESCRIBE),
        ("What is it like", Intent.DESCRIBE),
        ("How many people are there?", Intent.COUNT),
        ("How many cups are there?", Intent.COUNT),
        ("What is on the desk?", Intent.REASON),
        ("What is on the table?", Intent.REASON),
        ("What is on the chair?", Intent.REASON),
        ("What is it", Intent.DESCRIBE),
        ("What is this", Intent.DESCRIBE),
        ("What is that", Intent.DESCRIBE),
        ("What is on the label", Intent.READ),
        ("What is on the cover", Intent.READ),
        ("What does it say?", Intent.SIGN),
        ("What is he holding?", Intent.REASON),
        ("What is she holding?", Intent.REASON),
        ("What is it holding?", Intent.REASON),
        ("What is he doing?", Intent.ACTIVITY),
        ("What is she doing?", Intent.ACTIVITY),
        ("What is it doing?", Intent.ACTIVITY),
        ("What are they doing?", Intent.ACTIVITY),
        ("What colour is it?", Intent.DESCRIBE),
        ("What time is it?", Intent.TIME),
        ("Is it bright here?", Intent.BRIGHTNESS),
        ("Is it dark here?", Intent.BRIGHTNESS),
        ("Is it dim here?", Intent.BRIGHTNESS),
        ("Is it crowded here?", Intent.CROWD),
        ("What does this map say?", Intent.READ),
        ("What is this place", Intent.DESCRIBE),
        ("Is this path clear?", Intent.GROUND),
        ("Is this road clear?", Intent.GROUND),
        ("Is the floor clean", Intent.REASON),
        ("Are there any spills on the floor", Intent.REASON),
        ("Is the door open", Intent.REASON),
        ("Is the door closed", Intent.REASON),
        ("Where is the seat?", Intent.LOCATE),
    ],
)
def test_home_question_cheat_sheet_intents(text, intent):
    assert parse(text).intent is intent
    assert hands_free_intent(text) is True


def test_count_people_and_cups():
    from domain import Box, Detection

    assistant = build_assistant(describer=FakeDescriber())
    assistant.scene.detections = [
        Detection(box=Box(100, 100, 200, 300), label="person", score=0.92),
        Detection(box=Box(300, 100, 400, 300), label="person", score=0.91),
        Detection(box=Box(500, 300, 560, 360), label="cup", score=0.90),
    ]
    assert asyncio.run(assistant.ask("how many people are there")) == (
        "There are 2 people."
    )
    assert asyncio.run(assistant.ask("how many cups are there")) == (
        "There is 1 cup."
    )


def test_count_hedges_when_detection_is_low_confidence():
    from domain import Box, Detection

    class NoClip:
        name = "no-clip"
        error = "missing"
        available = staticmethod(lambda: False)

    assistant = build_assistant(describer=FakeDescriber())
    assistant.clip = NoClip()
    assistant.scene.detections = [
        Detection(box=Box(300, 100, 400, 300), label="cup", score=0.50),
    ]
    reply = asyncio.run(assistant.ask("how many cups are there"))
    assert "I am not sure" in reply
    assert "it could be 1 cup" in reply.lower()


@pytest.mark.parametrize(
    ("text", "target"),
    [
        ("How many?", None),
        ("How many are there?", None),
        ("How many do you see?", None),
        ("How many are in front of me?", None),
        ("How many of them are there?", None),
        ("How many are on the table?", None),
        ("Count them", None),
        ("How many cups are on the table?", "cups"),
        ("How many cups in front of me?", "cups"),
        ("Can you count the cups?", "cups"),
        ("Count the cups on the table", "cups"),
    ],
)
def test_bare_and_named_count_questions_parse(text, target):
    request = parse(text)
    assert request.intent is Intent.COUNT
    assert request.target == target
    assert hands_free_intent(text) is True


def test_how_many_follows_the_last_asked_object_even_when_it_was_missing():
    from domain import Box, Detection

    assistant = build_assistant(describer=FakeDescriber())
    assistant.clip = NoClip()
    assistant.scene.detections = []
    first = asyncio.run(assistant.ask("can you see cups on the table?"))
    assert "I don't see" in first

    assistant.scene.detections = [
        Detection(box=Box(140, 180, 200, 250), label="cup", score=0.92)
    ]
    reply = asyncio.run(assistant.ask("How many?"))
    assert reply == "There is 1 cup."


def test_how_many_follows_a_previous_count_even_after_other_turns():
    from domain import Box, Detection

    assistant = build_assistant(describer=FakeDescriber())
    assistant.clip = NoClip()
    assistant.scene.detections = [
        Detection(box=Box(140, 180, 200, 250), label="cup", score=0.92)
    ]
    assert asyncio.run(assistant.ask("How many cups are there?")) == (
        "There is 1 cup."
    )
    assert asyncio.run(assistant.ask("Many cups.")) == "There is 1 cup."
    assert asyncio.run(assistant.ask("How many?")) == "There is 1 cup."


def test_count_uses_zoomed_tile_scan_for_small_objects():
    from domain import Box, Detection

    cup = Detection(box=Box(150, 180, 175, 210), label="cup", score=0.85)
    detector = ZoomDetector([cup])
    assistant = build_assistant(describer=FakeDescriber(), detector=detector)
    assistant.clip = NoClip()
    assistant.scene.detections = []
    reply = asyncio.run(assistant.ask("how many cups in front of me?"))
    assert reply == "There is 1 cup."
    assert detector.tiled_calls
    assert detector.tiled_calls[-1]["confidence"] < assistant.settings.confidence


def test_count_merges_scene_and_zoomed_detections_without_double_counting():
    from domain import Box, Detection

    cup = Detection(box=Box(150, 180, 175, 210), label="cup", score=0.85)
    detector = ZoomDetector(
        [Detection(box=Box(150, 180, 175, 210), label="cup", score=0.80)]
    )
    assistant = build_assistant(describer=FakeDescriber(), detector=detector)
    assistant.clip = NoClip()
    assistant.scene.detections = [cup]
    reply = asyncio.run(assistant.ask("how many cups are there"))
    assert reply == "There is 1 cup."


def test_locate_uses_zoomed_tile_scan_for_small_far_object():
    from domain import Box, Detection

    cup = Detection(box=Box(300, 240, 340, 290), label="cup", score=0.80)
    detector = ZoomDetector([cup])
    assistant = build_assistant(describer=FakeDescriber(), detector=detector)
    assistant.clip = NoClip()
    assistant.scene.detections = []
    reply = asyncio.run(assistant.ask("where is the cup?"))
    assert "don't see" not in reply.lower()
    assert "cup" in reply.lower()
    assert detector.tiled_calls


def test_locate_miss_after_zoom_advises_against_moving_closer():
    assistant = build_assistant(describer=FakeDescriber(), detector=ZoomDetector([]))
    assistant.clip = NoClip()
    assistant.scene.detections = []
    reply = asyncio.run(assistant.ask("where is the cup?"))
    assert "I don't see" in reply
    assert "panning slowly" in reply
    assert "rather than moving closer" in reply


def test_scene_summary_includes_zoom_only_small_object():
    from domain import Box, Detection

    cup = Detection(box=Box(300, 220, 340, 270), label="cup", score=0.78)
    detector = ZoomDetector([cup])
    assistant = build_assistant(describer=FakeDescriber(), detector=detector)
    assistant.clip = NoClip()
    assistant.scene.detections = []
    assistant.scene.items = []
    reply = asyncio.run(assistant.ask("what is in front of me"))
    assert "Cup" in reply
    assert detector.tiled_calls


def test_describe_uses_zoomed_tile_scan_for_small_object():
    from domain import Box, Detection

    cup = Detection(box=Box(300, 240, 340, 290), label="cup", score=0.82)
    describer = StubDescriber("A small white cup.")
    detector = ZoomDetector([cup])
    assistant = build_assistant(describer=describer, detector=detector)
    assistant.clip = NoClip()
    assistant.scene.detections = []
    reply = asyncio.run(assistant.ask("describe the cup"))
    assert "cup" in reply.lower()
    assert describer.requests
    assert describer.requests[-1].hint == "cup"
    assert detector.tiled_calls


def test_time_question_answers_from_system_clock():
    assistant = build_assistant(describer=FakeDescriber())
    reply = asyncio.run(assistant.ask("what time is it"))
    assert reply.startswith("It is ")
    assert ":" in reply


@pytest.mark.parametrize(
    ("pixel", "question", "expected"),
    [
        (10, "is it dark here", "Yes, it looks dark here."),
        (70, "is it dim here", "Yes, it looks dim here."),
        (200, "is it bright here", "Yes, it looks bright here."),
        (10, "is it bright here", "No, it looks dark here."),
    ],
)
def test_brightness_question_uses_frame_luminance(pixel, question, expected):
    from adapters.capture.base import Frame

    assistant = build_assistant(describer=FakeDescriber())
    assistant.last_frame = Frame(
        jpeg=b"",
        width=640,
        height=480,
        timestamp=0.0,
        fps=12.0,
        image=np.full((480, 640, 3), pixel, dtype=np.uint8),
    )
    assert asyncio.run(assistant.ask(question)) == expected


def test_crowd_question_counts_people_and_hedges():
    from domain import Box, Detection

    assistant = build_assistant(describer=FakeDescriber())
    assistant.scene.detections = [
        Detection(box=Box(10 + 60 * i, 100, 50 + 60 * i, 300), label="person", score=0.9)
        for i in range(5)
    ]
    assert asyncio.run(assistant.ask("is it crowded here")).startswith(
        "Yes, it looks crowded"
    )
    assistant.scene.detections = assistant.scene.detections[:2]
    assert asyncio.run(assistant.ask("is it crowded here")).startswith(
        "No, it does not look crowded"
    )
    assistant.scene.detections = [
        Detection(box=Box(10, 100, 80, 300), label="person", score=0.50)
    ]
    reply = asyncio.run(assistant.ask("is it crowded here"))
    assert "I am not sure" in reply


def test_holding_question_uses_the_person_crop():
    from domain import Box, Detection

    describer = StubDescriber("He is holding a phone.")
    assistant = build_assistant(describer=describer)
    assistant.scene.detections = [
        Detection(box=Box(180, 60, 480, 350), label="person", score=0.95)
    ]
    reply = asyncio.run(assistant.ask("what is he holding"))
    assert "phone" in reply.lower()
    assert describer.requests[0].hint == "person"


def test_floor_clean_and_spills_ask_the_vlm_cautiously():
    describer = StubDescriber("I can't see any spills on the floor.")
    assistant = build_assistant(describer=describer)
    reply = asyncio.run(assistant.ask("are there any spills on the floor"))
    assert "spills" in reply
    assert "cannot tell" in describer.requests[0].question


def test_map_question_uses_ocr_first():
    describer = StubDescriber("should not be called")
    assistant = build_assistant(
        describer=describer,
        text_reader=FakeTextReader([TextLine("QUEEN'S ROAD CENTRAL", 0.95)]),
    )
    reply = asyncio.run(assistant.ask("what does this map say"))
    assert "QUEEN" in reply.upper()
    assert describer.requests == []
    assert parse("what is on the map").intent is Intent.READ


def test_what_does_it_say_falls_back_to_visible_ocr_text():
    ascriber = StubDescriber("should not be called")
    assistant = build_assistant(
        describer=ascriber,
        text_reader=FakeTextReader([TextLine("OPEN 9 TO 6", 0.95)]),
    )
    reply = asyncio.run(assistant.ask("what does it say"))
    assert "OPEN 9 TO 6" in reply
    assert ascriber.requests == []


def test_scene_summary_hedges_on_low_confidence_detection():
    from domain import Box, Detection

    assistant = build_assistant(describer=FakeDescriber())
    assistant.clip = NoClip()
    assistant.scene.detections = [
        Detection(box=Box(200, 120, 380, 420), label="chair", score=0.50)
    ]
    from domain import SceneItem, Band

    assistant.scene.items = [
        SceneItem(
            label="chair",
            band=Band.CLOSE,
            position="ahead",
            ratio=0.4,
            box=Box(200, 120, 380, 420),
        )
    ]
    reply = asyncio.run(assistant.ask("what is in front of me"))
    assert "I am not sure" in reply
    assert "Chair" in reply


def test_scene_summary_does_not_hedge_for_one_marginal_extra_box():
    from domain import Box, Detection
    from domain.scene import scene_items

    assistant = build_assistant(describer=FakeDescriber())
    assistant.clip = NoClip()
    detections = [
        Detection(box=Box(250, 60, 430, 450), label="person", score=0.94),
        Detection(box=Box(80, 200, 230, 380), label="chair", score=0.52),
        Detection(box=Box(440, 120, 490, 170), label="clock", score=0.58),
    ]
    assistant.scene.detections = detections
    assistant.scene.items = scene_items(
        detections,
        640,
        480,
        camera=assistant.camera,
        surface_height_m=assistant.settings.surface_height_m,
        min_ratio=assistant.settings.min_size_ratio,
    )
    reply = asyncio.run(assistant.ask("what is in front of me"))
    assert not reply.startswith("I am not sure.")
    assert "Person" in reply
    assert "Chair" in reply
    assert "Clock" in reply


def test_scene_summary_accepts_clip_confirmation_for_marginal_primary():
    from domain import Box, Detection
    from domain.scene import scene_items

    assistant = build_assistant(describer=FakeDescriber())
    assistant.clip = AgreeClip()
    detections = [
        Detection(box=Box(250, 60, 430, 450), label="person", score=0.52),
    ]
    assistant.scene.detections = detections
    assistant.scene.items = scene_items(
        detections,
        640,
        480,
        camera=assistant.camera,
        surface_height_m=assistant.settings.surface_height_m,
        min_ratio=assistant.settings.min_size_ratio,
    )
    reply = asyncio.run(assistant.ask("what is in front of me"))
    assert reply.startswith("Person")
    assert "I am not sure" not in reply


def test_crowd_answer_does_not_hedge_for_one_marginal_person():
    from domain import Box, Detection

    assistant = build_assistant(describer=FakeDescriber())
    assistant.clip = NoClip()
    assistant.scene.detections = [
        Detection(box=Box(10 + 60 * i, 100, 50 + 60 * i, 300), label="person", score=0.9)
        for i in range(4)
    ] + [
        Detection(box=Box(500, 100, 540, 300), label="person", score=0.50),
    ]
    reply = asyncio.run(assistant.ask("is it crowded here"))
    assert reply == "Yes, it looks crowded: I can see 5 people."


def test_seat_question_finds_a_chair():
    from domain import Box, Detection

    assistant = build_assistant(describer=FakeDescriber())
    assistant.scene.detections = [
        Detection(box=Box(200, 150, 400, 400), label="chair", score=0.92)
    ]
    reply = asyncio.run(assistant.ask("where is the seat"))
    assert "chair" in reply.lower()


def test_low_confidence_detection_gets_uncertain_answer():
    from domain import Box, Detection

    class NoClip:
        name = "no-clip"
        error = "missing"
        available = staticmethod(lambda: False)

    assistant = build_assistant(describer=StubDescriber("A red cup."))
    assistant.clip = NoClip()
    assistant.scene.detections = [
        Detection(box=Box(280, 260, 400, 400), label="cup", score=0.50)
    ]
    yes_no = asyncio.run(assistant.ask("is there a cup"))
    assert "It could be" in yes_no and "I am not sure" in yes_no
    where = asyncio.run(assistant.ask("where is the cup"))
    assert "I am not sure" in where and "it could be" in where.lower()
    described = asyncio.run(assistant.ask("describe the cup"))
    assert described.startswith("It could be.")


class SequenceDescriber:
    name = "stub-vlm"
    error = None

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []

    def describe(self, request):
        self.requests.append(request)
        if not self.answers:
            return "I am not sure."
        if len(self.answers) == 1:
            return self.answers[0]
        return self.answers.pop(0)


def test_he_him_memory_chain_who_behind_describe_doing():
    from domain import Box, Detection

    class NoPose:
        name = "no-pose"
        error = None

        def available(self):
            return False

    describer = SequenceDescriber(
        [
            "A man in a blue shirt.",
            "He is tall and wears glasses.",
            "He is reading a book.",
        ]
    )
    assistant = build_assistant(describer=describer)
    assistant.pose = NoPose()
    person = Detection(box=Box(180, 60, 480, 350), label="person", score=0.95)
    assistant.scene.detections = [person]

    first = asyncio.run(assistant.ask("who is behind me"))
    assert "man" in first.lower()
    referent = assistant.memory.resolve("him")
    assert referent is not None and referent.kind == "person"
    assert referent.box == person.box

    second = asyncio.run(assistant.ask("describe him"))
    assert "glasses" in second.lower()
    assert describer.requests[-1].hint == "person"
    # Same person crop, not the full frame.
    assert describer.requests[-1].image.shape[0] < 480
    describe_crop = describer.requests[-1].image.shape

    third = asyncio.run(assistant.ask("what is he doing"))
    assert "reading" in third.lower()
    assert describer.requests[-1].image.shape == describe_crop
    assert assistant.memory.resolve("he").detail == third


@pytest.mark.parametrize(
    "question",
    [
        "What are in the kitchen?",
        "What objects are there in the kitchen?",
        "What is in the kitchen?",
        "What's inside the fridge?",
        "What can you see in the kitchen?",
        "Name the things in the kitchen",
        "List the objects in the kitchen",
        "What are in the kitchen? What objects are there in the kitchen?",
        "What objects are here?",
        "What things are here?",
        "What objects in the room?",
        "What objects are in the room?",
        "Can we see any objects here?",
        "Do you see any objects here?",
        "Are there any objects here?",
        "What objects are on this table?",
        "What objects are there on the table?",
        "What are the objects in this room?",
        "What are all the things here?",
        "What objects are there?",
        "What are these?",
        "What are those?",
        "What do you see on the table?",
        "Tell me what objects are on the table",
        "What are all the visible objects?",
        "What are all the distilled objects?",
        "What are the visible objects?",
        "What is inside?",
        "What's inside?",
        "What is in here?",
        "What's in here?",
        "What objects are inside?",
        "What can you see inside?",
        "What can we see in here?",
        "Tell me what is inside",
        "What's inside the room?",
        "Name the objects here",
        "What is in this space?",
        "What objects are in this place?",
    ],
)
def test_place_contents_questions_are_describe_hands_free(question):
    assert parse(question).intent is Intent.DESCRIBE
    assert hands_free_intent(question) is True


def test_what_objects_are_in_the_kitchen_uses_full_frame_vlm():
    from domain import Box, Detection

    describer = StubDescriber("A fridge, a microwave, and a bottle.")
    assistant = build_assistant(describer=describer)
    assistant.scene.detections = [
        Detection(box=Box(0, 0, 260, 350), label="refrigerator", score=0.86),
        Detection(box=Box(260, 130, 290, 220), label="bottle", score=0.60),
    ]
    reply = asyncio.run(
        assistant.ask("What are in the kitchen? What objects are there in the kitchen?")
    )
    assert "fridge" in reply.lower()
    assert describer.requests
    assert describer.requests[-1].image.shape == (480, 640, 3)


def test_what_objects_are_here_answers_from_full_frame_vlm():
    describer = StubDescriber("A bookshelf, a desk, and a chair.")
    assistant = build_assistant(describer=describer)
    assistant.scene.detections = []
    assistant.scene.items = []
    reply = asyncio.run(assistant.ask("What objects are here?"))
    assert "bookshelf" in reply.lower()
    assert describer.requests
    assert describer.requests[-1].image.shape == (480, 640, 3)
    assert "Describe the main objects" in describer.requests[-1].question


def test_what_do_you_see_falls_back_to_vlm_when_detector_sees_nothing():
    describer = StubDescriber("A bookshelf with a window and curtains.")
    assistant = build_assistant(describer=describer)
    assistant.scene.detections = []
    assistant.scene.items = []
    reply = asyncio.run(assistant.ask("What do you see?"))
    assert "bookshelf" in reply.lower()
    assert describer.requests


def test_world_and_what_objects_are_on_this_table_recovers_phrase():
    from domain.asr_repair import repair_transcript

    result = repair_transcript("World and what objects are on this table?")
    assert parse(result.text).intent is Intent.DESCRIBE
    assert parse(result.text).target is None


def test_object_list_prompt_includes_detector_context():
    from domain import Box, Detection

    describer = StubDescriber("A microwave, a fridge, and a bottle.")
    assistant = build_assistant(describer=describer)
    assistant.scene.detections = [
        Detection(box=Box(0, 0, 260, 350), label="refrigerator", score=0.86),
        Detection(box=Box(459, 68, 544, 149), label="microwave", score=0.82),
    ]
    reply = asyncio.run(assistant.ask("What objects are on this table?"))
    assert "microwave" in reply.lower()
    question = describer.requests[-1].question
    assert "complete sentences" in question
    assert "comma-separated" in question
    assert "Detector context" in question


@pytest.mark.parametrize(
    "question",
    [
        "What on the table?",
        "What is on the table?",
        "What are on the table?",
        "Tell me what is on the desk?",
        "what on the table",
    ],
)
def test_on_table_questions_remain_reason_hands_free(question):
    assert parse(question).intent is Intent.REASON
    assert hands_free_intent(question) is True


def test_missing_is_and_common_asr_slips_for_table_questions():
    from domain.asr_repair import repair_transcript

    assert parse("what on the table").intent is Intent.REASON
    assert parse("what are on the table").intent is Intent.REASON
    assert parse("tell me what is on the desk").intent is Intent.REASON
    assert parse("what do you see on the table").intent is Intent.DESCRIBE
    fixed = repair_transcript("What are the table?").text
    assert parse(fixed).intent is Intent.REASON
    assert "table" in fixed


def test_bare_object_list_is_turned_into_a_complete_sentence():
    from adapters.models.smolvlm2 import _sentence_from_bare_list

    assert _sentence_from_bare_list("Chair, table, window.") == (
        "I can see chair, table and window."
    )
    assert _sentence_from_bare_list(
        "A laptop is on the table, and a chair is beside it."
    ) == "A laptop is on the table, and a chair is beside it."


def _room_match(kind="toilet", label="a toilet or bathroom", confident=True):
    from adapters.models.rooms import RoomMatch

    return RoomMatch(
        kind=kind,
        label=label,
        score=0.80 if confident else 0.20,
        margin=0.50 if confident else 0.02,
        second_kind="kitchen" if kind == "toilet" else "toilet",
        second_score=0.18,
        confident=confident,
        source="reference",
    )


@pytest.mark.parametrize(
    "question",
    [
        "what is this place",
        "where am i",
        "what is this room",
        "what kind of room is this",
        "what room am i in",
        "what kind of room am i in",
        "what is this location",
        "tell me what room this is",
        "describe this room",
    ],
)
def test_room_identity_questions_use_confident_room_match(question):
    describer = StubDescriber("A modern kitchen with white cabinets.")
    assistant = build_assistant(describer=describer)
    assistant.room_classifier = StubRoomClassifier(_room_match())
    reply = asyncio.run(assistant.ask(question))
    assert reply == "This looks like a toilet or bathroom."
    assert describer.requests == []


def test_room_identity_falls_back_to_vlm_when_room_is_uncertain():
    describer = StubDescriber("A quiet room with a table.")
    assistant = build_assistant(describer=describer)
    assistant.room_classifier = StubRoomClassifier(_room_match(confident=False))
    reply = asyncio.run(assistant.ask("what is this place"))
    assert reply == "A quiet room with a table."
    assert describer.requests


def test_room_check_answers_yes_and_no():
    assistant = build_assistant(describer=FakeDescriber())
    assistant.room_classifier = StubRoomClassifier(_room_match())
    assert asyncio.run(assistant.ask("is this a kitchen?")) == (
        "No, this looks like a toilet or bathroom, not a kitchen."
    )
    assert asyncio.run(assistant.ask("is this a toilet?")) == (
        "Yes, this looks like a toilet or bathroom."
    )
    assert asyncio.run(assistant.ask("am i in the bathroom?")) == (
        "Yes, this looks like a toilet or bathroom."
    )
    assert assistant.last_harness is None


def test_room_check_abstains_when_room_is_uncertain():
    assistant = build_assistant(describer=FakeDescriber())
    assistant.room_classifier = StubRoomClassifier(_room_match(confident=False))
    assert asyncio.run(assistant.ask("is this a kitchen?")) == (
        "I can't tell for sure whether this is a kitchen."
    )


def test_room_check_does_not_steal_toilet_sign_question():
    assistant = build_assistant(describer=FakeDescriber())
    assistant.room_classifier = StubRoomClassifier(_room_match())
    # "is this a toilet sign" is a sign question, not a room check.
    assert parse("is this a toilet sign?").intent is Intent.SIGN
    # The sign harness is out of scope here; just make sure the room check
    # path is not selected for the sign wording.
    assert not assistant._room_answer_conflicts("A toilet.", _room_match())


def test_what_is_inside_uses_room_context_and_corrects_kitchen_conflict():
    describer = StubDescriber("A modern kitchen with white cabinets.")
    assistant = build_assistant(describer=describer)
    assistant.room_classifier = StubRoomClassifier(_room_match())
    reply = asyncio.run(assistant.ask("What is inside?"))
    assert "kitchen" not in reply.lower()
    assert reply == "This looks like a toilet or bathroom."
    assert describer.requests
    question = describer.requests[-1].question.lower()
    assert "toilet or bathroom" in question
    assert describer.requests[-1].image.shape == (480, 640, 3)


def test_what_is_inside_keeps_non_conflicting_answer():
    describer = StubDescriber("A toilet, a sink, and a mirror.")
    assistant = build_assistant(describer=describer)
    assistant.room_classifier = StubRoomClassifier(_room_match())
    reply = asyncio.run(assistant.ask("what's in here?"))
    assert reply == "A toilet, a sink, and a mirror."
    assert "toilet or bathroom" in describer.requests[-1].question.lower()


def test_asks_room_contents_covers_inside_phrases():
    from domain.rooms import asks_room_contents

    for text in (
        "What is inside?",
        "What's inside?",
        "What is in here?",
        "What's in here?",
        "What is inside this room?",
        "What objects are inside?",
        "What can you see inside?",
        "What's inside the room?",
        "What is in this space?",
        "What objects are in this place?",
        "Name the objects here",
    ):
        assert asks_room_contents(text) is True
    for text in (
        "What is in front of me?",
        "What is on the table?",
        "What's inside the fridge?",
    ):
        assert asks_room_contents(text) is False


def test_scene_and_label_questions_are_not_stolen_by_place_contents():
    assert parse("what is in front of me").intent is Intent.SCENE
    assert parse("what's around me").intent is Intent.SCENE
    assert parse("what is on the table").intent is Intent.REASON
    assert parse("what is on the label").intent is Intent.READ


def test_count_then_describe_table_stays_consistent():
    from domain import Box, Detection

    describer = StubDescriber("A wooden table with two cups on it.")
    assistant = build_assistant(describer=describer)
    assistant.scene.detections = [
        Detection(box=Box(100, 250, 540, 450), label="dining table", score=0.94),
        Detection(box=Box(180, 220, 230, 270), label="cup", score=0.92),
        Detection(box=Box(260, 230, 310, 280), label="cup", score=0.91),
    ]
    count_reply = asyncio.run(assistant.ask("how many cups are there"))
    assert count_reply == "There are 2 cups."
    assert assistant.memory.last("count").detail == count_reply

    reply = asyncio.run(assistant.ask("describe this table"))
    assert "two cups" in reply.lower()
    question = describer.requests[-1].question
    assert "There are 2 cups." in question
    assert "Detector context" in question
    assert "consistent" in question.lower()


@pytest.mark.asyncio
async def test_alarm_and_wake_voice_toggles_and_yes_no_queries():
    assistant = build_assistant(describer=FakeDescriber())

    assert await assistant.ask("is alarm on") == "No, the alarm is off."
    assert await assistant.ask("is alarm off") == "Yes, the alarm is off."
    assert await assistant.ask("turn on alarm") == "Alarm on."
    assert assistant.settings.alerts_enabled is True
    assert await assistant.ask("is the alarm on") == "Yes, the alarm is on."
    assert await assistant.ask("is alarm off") == "No, the alarm is on."
    assert await assistant.ask("alarm off") == "Alarm off."
    assert assistant.settings.alerts_enabled is False

    assert await assistant.ask("is wake up on") == "Yes, wake up is on."
    assert await assistant.ask("is wakeup off") == "No, wake up is on."
    assert await assistant.ask("wake up off") == "Wake up off."
    assert assistant.settings.wake_enabled is False
    assert await assistant.ask("is wakeup on") == "No, wake up is off."
    assert await assistant.ask("turn on wake up") == "Wake up on."
    assert assistant.settings.wake_enabled is True
    assert await assistant.ask("is wake up on") == "Yes, wake up is on."
    assert await assistant.ask("wake up off") == "Wake up off."
    assert assistant.settings.wake_enabled is False
    if assistant._wake_task is not None:
        assistant._wake_task.cancel()
    await assistant.shutdown()


def test_vlm_describes_person_activity_when_pose_abstains():
    from domain import Box, Detection

    class NoPose:
        name = "no-pose"
        error = None

        def available(self):
            return False

    assistant = build_assistant(describer=StubDescriber("The person is reading a book."))
    assistant.pose = NoPose()
    assistant.last_frame = type(assistant.last_frame)(
        jpeg=b"",
        width=640,
        height=360,
        timestamp=0.0,
        fps=12.0,
        image=np.zeros((360, 640, 3), dtype=np.uint8),
    )
    assistant.scene.detections = [
        Detection(box=Box(180, 60, 480, 350), label="person", score=0.95)
    ]
    assistant.scene.activities = []
    reply = asyncio.run(assistant.ask("What is he doing?"))
    assert "reading" in reply.lower()


def test_what_is_it_like_keeps_pronoun_for_memory():
    request = parse("what is it like")
    assert request.intent is Intent.DESCRIBE
    assert request.reference == "it"


def test_what_is_he_like_uses_the_centre_person_crop():
    from domain import Box, Detection

    describer = StubDescriber("He is wearing a yellow shirt.")
    assistant = build_assistant(describer=describer)
    assistant.scene.detections = [
        Detection(box=Box(0, 40, 120, 350), label="person", score=0.95),
        Detection(box=Box(220, 40, 420, 350), label="person", score=0.95),
    ]
    reply = asyncio.run(assistant.ask("What is he like?"))
    assert "yellow" in reply.lower()
    assert describer.requests
    assert describer.requests[0].hint == "person"
    # The centred person crop is used, not the whole 640x480 frame.
    assert describer.requests[0].image.shape[0] < 480


def test_describe_him_also_targets_the_person():
    from domain import Box, Detection

    describer = StubDescriber("He is sitting at a desk.")
    assistant = build_assistant(describer=describer)
    assistant.scene.detections = [
        Detection(box=Box(220, 40, 420, 350), label="person", score=0.95)
    ]
    reply = asyncio.run(assistant.ask("Describe him."))
    assert "sitting" in reply.lower()
    assert describer.requests[0].hint == "person"


def test_whats_the_bookshelf_like_falls_back_to_full_frame_vlm():
    describer = StubDescriber("A tall bookshelf full of books.")
    assistant = build_assistant(describer=describer)

    class NoClip:
        name = "no-clip"
        error = "missing"
        available = staticmethod(lambda: False)

    assistant.clip = NoClip()
    reply = asyncio.run(assistant.ask("What's the book shelf like?"))
    assert "bookshelf" in reply.lower()
    assert describer.requests[0].image.shape == (480, 640, 3)


def test_describe_bookshelf_with_real_vlm_falls_back_to_full_frame():
    from domain import Box, Detection

    describer = StubDescriber("A bookshelf full of books.")
    assistant = build_assistant(describer=describer)
    assistant.scene.detections = [
        Detection(box=Box(300, 100, 420, 220), label="clock", score=0.9)
    ]

    class NoClip:
        name = "no-clip"
        error = "missing"
        available = staticmethod(lambda: False)

    assistant.clip = NoClip()
    for question in (
        "Can you describe the book shelf?",
        "K described the book shelf.",
        "K Oh, K described the bookshelf.",
    ):
        reply = asyncio.run(assistant.ask(question))
        assert "bookshelf" in reply.lower()


@pytest.mark.asyncio
async def test_noisy_asr_transcript_recovers_whats_behind_me_hands_free():
    describer = StubDescriber("A wall is behind you.")
    assistant = build_assistant(describer=describer)
    noisy = "What is hearing is nine of them. What's behind me? What's behind me?"
    reply = await assistant.handle_wake_text(noisy)
    assert reply == "A wall is behind you."
    assert describer.requests
    assert "behind" in describer.requests[0].question
    # The repair is visible in the snapshot for diagnosis.
    assert assistant.last_repairs


def test_ocr_unavailable_or_failing_falls_back_to_the_vlm():
    class BrokenReader:
        name = "broken-ocr"
        error = "OCR unavailable"

        def available(self):
            return True

        def read(self, image):
            raise RuntimeError("ocr crashed")

    describer = StubDescriber("The label shows a red warning.")
    assistant = build_assistant(
        describer=describer,
        text_reader=BrokenReader(),
    )
    reply = asyncio.run(assistant.ask("what is on the label"))
    assert "warning" in reply.lower()
    assert len(describer.requests) == 1


def test_reason_question_asks_the_vlm_with_a_cautious_prompt():
    describer = StubDescriber("The stove looks off.")
    assistant = build_assistant(describer=describer)
    reply = asyncio.run(assistant.ask("is the stove off"))
    assert "off" in reply.lower()
    request = describer.requests[0]
    assert "stove" in request.question
    assert "cannot tell" in request.question


def test_colour_question_about_unboxed_clothing_uses_full_frame_vlm():
    describer = StubDescriber("The shirt is blue.")
    assistant = build_assistant(describer=describer)
    reply = asyncio.run(assistant.ask("what colour is this shirt"))
    assert "blue" in reply.lower()
    assert describer.requests
    assert describer.requests[0].image.shape == (480, 640, 3)


def test_reason_without_a_model_does_not_guess():
    assistant = build_assistant(describer=FakeDescriber())
    reply = asyncio.run(assistant.ask("is the door locked"))
    assert "can't" in reply.lower() or "cannot" in reply.lower()


def test_spatial_question_uses_full_frame_not_the_person_crop():
    describer = StubDescriber("A bus is behind the person.")
    assistant = build_assistant(describer=describer)
    # Give the assistant a person detection; behind-the-person needs the frame.
    from domain import Box, Detection

    assistant.scene.detections = [
        Detection(box=Box(40, 20, 200, 460), label="person", score=0.95)
    ]
    reply = asyncio.run(assistant.ask("what's behind this person"))
    assert "bus" in reply.lower()
    assert len(describer.requests) == 1
    assert describer.requests[0].image.shape == (480, 640, 3)
    assert "behind" in describer.requests[0].question


def test_whats_on_the_desk_goes_to_the_vlm():
    describer = StubDescriber("A mug and a notebook are on the desk.")
    assistant = build_assistant(describer=describer)
    reply = asyncio.run(assistant.ask("what's on the desk"))
    assert "mug" in reply.lower()
    assert describer.requests
    assert describer.requests[0].image.shape == (480, 640, 3)


def test_what_else_behind_the_person_goes_to_the_vlm_full_frame():
    describer = StubDescriber("A window and a plant are behind the person.")
    assistant = build_assistant(describer=describer)
    from domain import Box, Detection

    assistant.scene.detections = [
        Detection(box=Box(40, 20, 200, 460), label="person", score=0.95)
    ]
    reply = asyncio.run(assistant.ask("what else are behind the person"))
    assert "window" in reply.lower()
    assert describer.requests
    assert describer.requests[0].image.shape == (480, 640, 3)


def test_what_is_this_prefers_the_object_at_the_center():
    from domain import Box, Detection

    assistant = build_assistant(describer=FakeDescriber())
    # Big chair at the left edge, smaller cup at the camera centre.
    assistant.scene.detections = [
        Detection(box=Box(10, 20, 210, 420), label="chair", score=0.9),
        Detection(box=Box(280, 180, 360, 300), label="cup", score=0.9),
    ]
    reply = asyncio.run(assistant.ask("what is this"))
    assert "cup" in reply.lower()


def test_what_is_it_uses_center_object_and_ignores_stale_memory():
    from domain import Box, Detection
    from domain.memory import Referent

    assistant = build_assistant(describer=FakeDescriber())
    assistant.memory.remember(Referent(kind="object", label="chair"))
    assistant.scene.detections = [
        Detection(box=Box(10, 20, 210, 420), label="chair", score=0.9),
        Detection(box=Box(280, 180, 360, 300), label="cup", score=0.9),
    ]
    reply = asyncio.run(assistant.ask("what is it"))
    assert "cup" in reply.lower()


def test_what_is_this_falls_back_to_the_largest_object_off_center():
    from domain import Box, Detection

    assistant = build_assistant(describer=FakeDescriber())
    assistant.scene.detections = [
        Detection(box=Box(10, 20, 160, 300), label="cup", score=0.9),
        Detection(box=Box(380, 20, 630, 460), label="chair", score=0.9),
    ]
    reply = asyncio.run(assistant.ask("what is this"))
    assert "chair" in reply.lower()


def test_tell_me_about_sofa_falls_back_to_full_frame_vlm():
    describer = StubDescriber("A grey sofa against the wall.")
    assistant = build_assistant(describer=describer)

    class NoClip:
        name = "no-clip"
        error = "missing"
        available = staticmethod(lambda: False)

    assistant.clip = NoClip()
    reply = asyncio.run(assistant.ask("tell me about the sofa"))
    assert "sofa" in reply.lower()
    assert describer.requests
    assert describer.requests[0].image.shape == (480, 640, 3)
