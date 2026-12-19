# Author: David Li, SISHK

"""Conversation memory: "it" must mean what the user just asked about."""

import pytest

from domain import Band, Box, SceneItem
from domain.memory import ConversationMemory, Referent


def item(label: str, ratio: float, position: str = "ahead") -> SceneItem:
    return SceneItem(
        label=label,
        band=Band.NEAR,
        position=position,
        ratio=ratio,
        box=Box(0, 0, 10, 10),
    )


def test_it_falls_back_to_the_largest_object_before_any_question():
    memory = ConversationMemory()
    memory.observe([item("chair", 0.3), item("cup", 0.1)])
    referent = memory.resolve("it", now=1.0)
    assert referent is not None and referent.label == "chair"


def test_it_prefers_what_the_assistant_just_answered_about():
    memory = ConversationMemory()
    memory.observe([item("chair", 0.3), item("cup", 0.1)])
    memory.remember(Referent(kind="object", label="cup", position="left"))
    referent = memory.resolve("it", now=1.0)
    assert referent is not None and referent.label == "cup"


def test_explicit_label_wins_over_the_last_referent():
    memory = ConversationMemory()
    memory.observe([item("chair", 0.3), item("cup", 0.1)])
    memory.remember(Referent(kind="object", label="cup"))
    referent = memory.resolve("the chair", now=1.0)
    assert referent is not None and referent.label == "chair"


def test_sign_and_place_referents_are_typed():
    memory = ConversationMemory()
    memory.remember(
        Referent(
            kind="sign",
            label="MTR exit sign",
            position="right",
            detail="Exit B is ahead, toward First Street.",
        )
    )
    memory.remember(Referent(kind="place", label="bus stop", detail="Yes, a bus stop."))
    assert memory.resolve("this exit").label == "MTR exit sign"
    assert memory.resolve("the sign").label == "MTR exit sign"
    assert memory.resolve("bus stop").label == "bus stop"
    assert memory.resolve("it").label == "bus stop"


def test_person_pronouns_resolve_to_the_last_person():
    memory = ConversationMemory()
    assert memory.resolve("he") is None
    memory.remember(
        Referent(
            kind="person",
            label="person",
            box=Box(10, 10, 100, 200),
            detail="A man in a blue shirt.",
        )
    )
    for word in ("he", "him", "she", "her", "they", "them"):
        assert memory.resolve(word).label == "person"
    assert memory.resolve("him").detail == "A man in a blue shirt."
    assert memory.resolve("him").box == Box(10, 10, 100, 200)


def test_non_primary_count_does_not_replace_the_last_referent():
    memory = ConversationMemory()
    memory.remember(Referent(kind="person", label="person", detail="A man."))
    memory.remember(
        Referent(kind="count", label="cup", detail="There are 2 cups."),
        primary=False,
    )
    assert memory.resolve("him").kind == "person"
    assert memory.resolve("it").label == "person"
    assert memory.last("count").detail == "There are 2 cups."


def test_query_is_remembered_without_replacing_it():
    memory = ConversationMemory()
    memory.remember(Referent(kind="object", label="chair", at=1.0))
    memory.remember_query("cups", now=2.0)
    assert memory.last_query(now=3.0).label == "cup"
    assert memory.count_referent(now=3.0).label == "cup"
    # "describe it" still points at the primary object, not the query target.
    assert memory.resolve("it", now=3.0).label == "chair"
    memory.clear()
    assert memory.last_query(now=3.0) is None


def test_count_referent_prefers_the_most_recent_noun():
    memory = ConversationMemory()
    memory.remember_query("cup", now=1.0)
    memory.remember(Referent(kind="object", label="bottle", at=2.0), now=2.0)
    assert memory.count_referent(now=3.0).label == "bottle"
    memory.remember(
        Referent(kind="count", label="cup", detail="There are 2 cups."),
        now=4.0,
        primary=False,
    )
    assert memory.count_referent(now=4.0).label == "cup"


def test_stale_referents_are_forgotten():
    memory = ConversationMemory(max_age=10.0)
    memory.observe([item("cup", 0.1)])
    memory.remember(Referent(kind="object", label="cup", at=1.0))
    assert memory.resolve("it", now=20.0) is not None  # scene fallback
    assert memory.last(now=20.0) is None


def test_turns_are_bounded():
    memory = ConversationMemory(max_turns=3)
    for index in range(5):
        memory.note_turn(f"q{index}", f"a{index}", "scene", now=float(index))
    assert [turn.heard for turn in memory.turns] == ["q2", "q3", "q4"]


def test_clear_removes_context():
    memory = ConversationMemory()
    memory.remember(Referent(kind="object", label="cup"))
    memory.clear()
    assert memory.last() is None
    assert memory.resolve("it") is None


@pytest.mark.parametrize("word", ["the", "a", "the sign", "the exit"])
def test_articles_do_not_break_sign_lookup(word):
    memory = ConversationMemory()
    memory.remember(Referent(kind="sign", label="MTR exit sign"))
    assert memory.resolve(word) is not None
