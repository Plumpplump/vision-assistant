# Author: David Li, SISHK

"""Floor-label parsing and the bundled PP-OCRv6-small adapter."""

import pytest

from adapters.ocr import UnavailableTextReader, create_text_reader
from domain.intents import Intent, hands_free_intent, parse
from domain.ocr import TextLine, floor_from_lines, parse_floor_text


@pytest.mark.parametrize(
    ("text", "floor"),
    [
        ("12/F", 12),
        ("12 / F", 12),
        ("Level 3", 3),
        ("FLOOR 7", 7),
        ("L2", 2),
        ("3rd floor", 3),
        ("12樓", 12),
        ("G", 0),
        ("GF", 0),
        ("Ground Floor", 0),
        ("地下", 0),
        ("B1", -1),
        ("Basement 2", -2),
        ("地庫2", -2),
        ("Lower Ground", -1),
        ("Exit B", None),
        ("Central", None),
        ("Fire exit", None),
    ],
)
def test_parse_floor_text(text, floor):
    assert parse_floor_text(text) == floor


def test_floor_from_lines_picks_the_most_confident_floor():
    lines = [
        TextLine("Fire exit", 0.99),
        TextLine("Level 4", 0.72),
        TextLine("12/F", 0.91),
    ]
    reading = floor_from_lines(lines)
    assert reading is not None
    assert reading.floor == 12
    assert reading.text == "12/F"


@pytest.mark.parametrize(
    "text",
    [
        "what floor am i on",
        "which floor is this",
        "read the floor sign",
        "am i upstairs",
    ],
)
def test_floor_questions_are_a_floor_intent(text):
    assert parse(text).intent is Intent.FLOOR
    assert hands_free_intent(text) is True


def test_missing_rapidocr_degrades_to_an_unavailable_reader():
    # Do not instantiate RapidOCR here even if the optional package is
    # installed: creating its ONNX pipeline inside the unit suite is slow and
    # has crashed the interpreter during session teardown.
    reader = UnavailableTextReader("not installed")
    assert reader.available() is False
    assert reader.error
    assert reader.read(None) == []

    disabled = create_text_reader("none")
    assert disabled.available() is False
    assert disabled.read(None) == []
