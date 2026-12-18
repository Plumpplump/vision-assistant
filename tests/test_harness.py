# Author: David Li, SISHK

"""The model harness: bounded loop, schema, evidence, graceful degradation."""

import numpy as np
import pytest

from adapters.detection.signs import SignCandidate
from adapters.models.base import DescriberError
from app.harness import ModelHarness
from domain import Box, ConversationMemory, Referent
from domain.harness import schema_for
from domain.intents import Intent, parse
from domain.signs import SignKind, SignReading

IMAGE = np.zeros((480, 640, 3), dtype=np.uint8)


class StubClip:
    name = "stub-clip"

    def __init__(self, scores):
        self.scores = scores
        self.classified = 0

    def available(self):
        return True

    def embed_concepts(self, prompts):
        return {key: np.ones(4, dtype=np.float32) for key in prompts}

    def classify(self, image, embeddings):
        self.classified += 1
        return list(self.scores.items())


class StubSigns:
    name = "stub-signs"
    error = None

    def __init__(self, candidates):
        self.candidates = candidates
        self.hint = None

    def detect(self, image, hint=None):
        self.hint = hint
        return list(self.candidates)


class StubDescriber:
    name = "stub-vlm"
    error = None

    def __init__(self, text="", error=None):
        self.text = text
        self._error = error
        self.requests = []

    def describe(self, request):
        self.requests.append(request)
        if self._error:
            raise DescriberError(self._error)
        return self.text


def candidate(kind=SignKind.EXIT) -> SignCandidate:
    return SignCandidate(kind, Box(80, 40, 560, 200), 0.8, "stub panel")


def schema(text, memory=None):
    request = parse(text)
    return schema_for(request, text, memory or ConversationMemory())


def test_exit_sign_is_read_and_answered_concisely():
    vlm = StubDescriber("Exit B, First Street.")
    harness = ModelHarness(
        clip=StubClip({"exit": 0.31}),
        describer=vlm,
        signs=StubSigns([candidate()]),
    )
    result = harness.run(schema("where is exit B"), IMAGE)

    assert result.text == "Exit B is ahead, toward First Street."
    assert result.sign is not None
    assert result.sign.exit_code == "B"
    assert result.confidence > 0.5
    assert [step.tool for step in result.steps] == ["signs", "clip", "vlm"]
    assert any(evidence.source == "vlm" for evidence in result.evidence)
    assert vlm.requests[0].detail and vlm.requests[0].detail > 128


def test_place_answer_for_a_bus_stop():
    harness = ModelHarness(
        clip=StubClip({"bus_stop": 0.40}),
        describer=StubDescriber("KMB stop H2."),
        signs=StubSigns([candidate(SignKind.BUS_STOP)]),
    )
    result = harness.run(schema("is this a bus stop"), IMAGE)
    assert result.text == "Yes, this is a bus stop sign, ahead."
    assert result.place == "bus stop"
    assert all(step.tool != "vlm" for step in result.steps)


def test_no_candidate_and_weak_clip_says_no_sign():
    harness = ModelHarness(
        clip=StubClip({"exit": 0.10}),
        describer=StubDescriber("Exit A"),
        signs=StubSigns([]),
    )
    result = harness.run(schema("where is the exit"), IMAGE)
    assert "green EXIT" in result.text
    assert result.fallback is True


def test_whole_frame_clip_can_find_a_sign_without_a_shape_candidate():
    harness = ModelHarness(
        clip=StubClip({"bus_stop": 0.45}),
        describer=StubDescriber(""),
        signs=StubSigns([]),
    )
    result = harness.run(schema("is this a bus stop"), IMAGE)
    assert result.sign is not None and result.sign.kind is SignKind.BUS_STOP
    assert "bus stop" in result.text.lower()


def test_shape_kind_is_kept_when_clip_disagrees_on_an_exit_panel():
    harness = ModelHarness(
        clip=StubClip({"entrance": 0.50, "exit": 0.20}),
        describer=StubDescriber(""),
        signs=StubSigns([candidate(SignKind.EXIT)]),
    )
    result = harness.run(schema("where is the exit"), IMAGE)
    assert result.sign is not None and result.sign.kind is SignKind.EXIT


def test_generic_direction_panel_can_be_refined_by_clip():
    harness = ModelHarness(
        clip=StubClip({"exit": 0.45, "direction": 0.20}),
        describer=StubDescriber(""),
        signs=StubSigns([candidate(SignKind.DIRECTION)]),
    )
    result = harness.run(schema("where is the exit"), IMAGE)
    assert result.sign is not None and result.sign.kind is SignKind.EXIT


def test_fake_describer_still_identifies_the_sign_type():
    class Fake(StubDescriber):
        name = "fake"

    harness = ModelHarness(
        clip=StubClip({"exit": 0.31}),
        describer=Fake("should not be called"),
        signs=StubSigns([candidate()]),
    )
    result = harness.run(schema("what type of sign is this"), IMAGE)
    assert result.text.startswith("This is an MTR exit sign")
    assert all(step.tool != "vlm" for step in result.steps)


def test_a_vlm_failure_keeps_the_shape_answer():
    harness = ModelHarness(
        clip=StubClip({"exit": 0.31}),
        describer=StubDescriber(error="bundle missing"),
        signs=StubSigns([candidate()]),
    )
    result = harness.run(schema("what does the sign say"), IMAGE)
    assert result.sign is not None and result.sign.kind is SignKind.EXIT
    assert "can't read" in result.text or "exit sign" in result.text.lower()


def test_missing_image_is_explained():
    result = ModelHarness().run(schema("where is the exit"), None)
    assert "picture" in result.text
    assert result.fallback is True


def test_pronoun_is_resolved_from_memory():
    memory = ConversationMemory()
    memory.remember(
        Referent(kind="sign", label="MTR exit sign", detail="Exit B is ahead.")
    )
    parsed = schema("describe it", memory)
    assert parsed.intent is Intent.DESCRIBE
    assert parsed.referent is not None
    assert parsed.referent.kind == "sign"


def test_hint_kind_matches_the_requested_place():
    from domain.harness import hint_kind

    assert hint_kind(schema("is this a bus stop")) is SignKind.BUS_STOP
    assert hint_kind(schema("where is exit B")) is SignKind.EXIT
    assert hint_kind(schema("is this an mtr station")) is SignKind.ENTRANCE


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("what does the sign say", Intent.SIGN),
        ("where is the exit", Intent.SIGN),
        ("which direction is this exit", Intent.SIGN),
        ("is this a bus stop", Intent.PLACE),
        ("which station is this", Intent.PLACE),
    ],
)
def test_schema_keeps_the_parsed_intent(text, intent):
    assert schema(text).intent is intent


def test_hint_candidate_is_considered_even_beyond_the_three_crop_budget():
    candidates = [
        candidate(SignKind.BUS_STOP),
        candidate(SignKind.BUS_STOP),
        candidate(SignKind.BUS_STOP),
        candidate(SignKind.DIRECTION),
    ]
    harness = ModelHarness(
        clip=StubClip({"direction": 0.45, "bus_stop": 0.10}),
        describer=StubDescriber(""),
        signs=StubSigns(candidates),
    )
    result = harness.run(schema("which direction is this sign"), IMAGE)
    assert result.sign is not None
    assert result.sign.kind is SignKind.DIRECTION


def test_a_negative_vlm_reading_abstains_in_a_room():
    harness = ModelHarness(
        clip=StubClip({"toilet": 0.10, "bus_stop": 0.09}),
        describer=StubDescriber("The sign is not clearly visible in the image."),
        signs=StubSigns([candidate(SignKind.BUS_STOP)]),
    )
    result = harness.run(schema("is this a bus stop"), IMAGE)
    assert result.fallback is True
    assert "bus stop" in result.text.lower()
    assert not result.text.startswith("Yes")


def test_weak_heuristic_without_clip_support_abstains():
    harness = ModelHarness(
        clip=StubClip({"toilet": 0.10, "bus_stop": 0.09}),
        describer=StubDescriber(""),
        signs=StubSigns([candidate(SignKind.BUS_STOP)]),
    )
    result = harness.run(schema("is this a bus stop"), IMAGE)
    assert result.fallback is True
    assert not result.text.startswith("Yes")
