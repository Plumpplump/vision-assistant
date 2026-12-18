# Author: David Li, SISHK

"""The vocabulary is the contract between speech, YOLO and MobileCLIP2."""

from domain.lexicon import (
    HOME_OBJECTS,
    OFFICE_OBJECTS,
    SIGN_CONCEPTS,
    STREET_OBJECTS,
    canonical_object,
    clip_prompts,
    concepts_for_group,
    is_object_word,
    object_words,
)
from domain.signs import SignKind


def test_every_setting_has_common_objects():
    assert "cup" in HOME_OBJECTS
    assert "keyboard" in OFFICE_OBJECTS
    assert "traffic light" in STREET_OBJECTS
    assert len(object_words()) > 100


def test_groups_are_addressable():
    assert "mug" in concepts_for_group("home")
    assert "monitor" in concepts_for_group("office")
    assert "bus stop" in concepts_for_group("street")
    assert len(concepts_for_group()) >= len(HOME_OBJECTS)


def test_everyday_and_plural_words_map_to_one_target():
    assert canonical_object("mugs") == "cup"
    assert canonical_object("the sofas") == "couch"
    assert canonical_object("my keys") == "keys"
    assert canonical_object("cellphone") == "cell phone"
    assert canonical_object("chairs") == "chair"
    assert canonical_object("glasses") == "glasses"
    assert canonical_object("scissors") == "scissors"
    assert canonical_object("clothes") == "clothes"
    assert is_object_word("bottles") is True
    assert is_object_word("banana") is False


def test_clip_prompts_are_singular_and_article_free():
    assert "a photo of a key" in clip_prompts("keys")
    assert "a photo of a glasses" not in clip_prompts("glasses")
    assert "a pair of glasses" in clip_prompts("glasses")


def test_sign_concepts_cover_every_sign_kind():
    keys = {concept.key for concept in SIGN_CONCEPTS}
    for kind in SignKind:
        if kind is SignKind.UNKNOWN:
            continue
        assert kind.value in keys, f"missing CLIP prompts for {kind}"
    assert all(concept.prompts for concept in SIGN_CONCEPTS)
