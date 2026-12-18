# Author: David Li, SISHK

"""Transit-word ASR repair must be helpful, deterministic and conservative."""

import pytest

from domain.asr_repair import repair_transcript


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        ("where is the acid", "where is the exit"),
        ("where is the essay", "where is the exit"),
        ("where's the essay", "where's the exit"),
        ("which direction is this asset", "which direction is this exit"),
        ("is this an essence", "is this an exit"),
        ("find the exit", "find the exit"),
        ("where is exit b", "where is exit b"),
    ],
)
def test_exit_mishearings_are_repaired(heard, expected):
    result = repair_transcript(heard)
    assert result.text == expected
    assert result.changed is (heard != expected)


def test_bus_stop_is_repaired_as_a_phrase():
    result = repair_transcript("where is the bust stop")
    assert result.text == "where is the bus stop"
    assert any(correction.fixed == "bus stop" for correction in result.corrections)


def test_plural_nouns_are_left_alone():
    for text in (
        "where are the exits",
        "where are the bus stops",
        "where are the signs",
    ):
        assert repair_transcript(text).text == text


def test_ticket_machine_is_repaired_from_ticked():
    result = repair_transcript("where is the ticked machine")
    assert result.text == "where is the ticket machine"


@pytest.mark.parametrize(
    "text",
    [
        "what is acid",
        "I like acid",
        "is this a cup",
        "where is the cup",
        "what does the essay say",
        "stop",
        "mute",
        "what is in front of me",
    ],
)
def test_everyday_and_general_sentences_are_left_alone(text):
    assert repair_transcript(text).text == text


def test_repair_can_be_disabled():
    result = repair_transcript("where is the acid", enabled=False)
    assert result.text == "where is the acid"
    assert not result.changed


def test_punctuation_and_case_are_preserved():
    result = repair_transcript("Where is the Acid?")
    assert result.text == "Where is the Exit?"


def test_summary_is_readable():
    result = repair_transcript("where is exit b and the bust stop")
    assert "bust stop" in result.summary()
