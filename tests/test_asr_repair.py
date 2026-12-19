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


@pytest.mark.parametrize(
    ("heard", "expected"),
    [
        (
            "What is hearing is nine of them. What's behind me? What's behind me?",
            "What's behind me",
        ),
        ("what is behine me", "what is behind me"),
        ("whats behind this person", "what's behind this person"),
        ("what is in front on me", "what is in front of me"),
        ("what is in frnt of me", "what is in front of me"),
        ("uh what's behind me please", "what's behind me"),
        ("what does the lable say", "what does the label say"),
        ("what is on the labal", "what is on the label"),
        ("Time on the wake up.", "turn on the wake up."),
        ("Hello what is it for me?", "Hello what is in front of me?"),
        ("What are texts?", "what are these?"),
        ("What are Jacks?", "what are those?"),
        ("Many cups.", "how many cups."),
        ("Can't how many?", "how many?"),
        ("See the cups now.", "can you see the cups now."),
        ("What are all the distilled objects?", "What are all the visible objects?"),
        ("What do you sea?", "What do you see?"),
        ("what is this buck?", "what is this book?"),
        ("You see the cups?", "do you see the cups?"),
        ("What are dose?", "what are those?"),
        ("What are this?", "what are these?"),
        ("what are I in the room?", "what are in the room?"),
        ("What is in the kitchin?", "What is in the kitchen?"),
        ("what is on the cealing", "what is on the ceiling"),
        ("what is on the countert", "what is on the counter"),
        ("how meny cups are there", "how many cups are there"),
        ("Wait. What's this place?", "What's this place?"),
    ],
)
def test_hotword_mistranscriptions_are_repaired(heard, expected):
    result = repair_transcript(heard)
    assert result.text == expected
    assert result.changed is (heard != expected)


@pytest.mark.parametrize(
    ("heard", "intent"),
    [
        ("Hello What is it for me?", "scene"),
        ("What are texts?", "describe"),
        ("What are Jacks?", "describe"),
        ("World and what objects are on this table?", "describe"),
        ("What are all the distilled objects?", "describe"),
        ("What on the table?", "reason"),
        ("What are the table?", "reason"),
        ("Many cups.", "count"),
        ("Can't how many?", "count"),
        ("See the cups now.", "check"),
        ("What do you sea?", "scene"),
        ("What is this buck?", "describe"),
        ("what are I in the room?", "describe"),
        ("how meny cups are there", "count"),
        ("What is in the kitchin?", "describe"),
        ("Can we see any objects here?", "describe"),
        ("What objects in the room?", "describe"),
        ("Wait. What's this place?", "describe"),
    ],
)
def test_observed_noisy_transcripts_become_commands(heard, intent):
    from domain.intents import parse

    result = repair_transcript(heard)
    assert parse(result.text).intent.value == intent


def test_noisy_utterances_without_a_command_stay_unchanged():
    for text in (
        "Lots of",
        "Me.",
        "and cut out the squeezing outside.",
        "Yo Yuma Kaisenga kind of got it.",
    ):
        assert repair_transcript(text).text == text


def test_long_background_speech_is_not_shortened_into_a_command():
    text = (
        "so we were talking about the room and the weather and I said "
        "what is this place to my friend yesterday"
    )
    assert repair_transcript(text).text == text
