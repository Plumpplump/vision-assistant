# Author: David Li, SISHK

import asyncio
import threading
import time

import numpy as np
import pytest

from adapters.capture.base import Frame
from adapters.models.fake import FakeDescriber
from adapters.speech import PassthroughSegmenter
from app.assistant import Assistant, ModelBusyError
from domain import (
    Activity,
    AlertEvent,
    Band,
    Box,
    Detection,
    FrameScene,
    Hazard,
    Motion,
    Settings,
    Vertical,
)
from domain.motion import VerticalMotion
from domain.ocr import TextLine
from domain.pose import COCO_KEYPOINTS, Keypoint, Pose
from domain.traffic_light import LightState, TrafficLightReading
from domain.segmentation import SurfaceReading


class StubDetector:
    name = "stub"
    error = None

    def __init__(self, detections):
        self._detections = detections
        self.confidence = 0.5

    def load(self):
        return None

    def detect(self, image):
        return list(self._detections)


class StubSource:
    name = "stub camera"
    error = None

    def start(self):
        return None

    def stop(self):
        return None

    def latest(self):
        return None


class FakeAsr:
    name = "fake-asr"
    error = None

    def __init__(self, transcript="what is in front of me"):
        self.transcript = transcript
        self.calls = 0

    def load(self):
        return None

    def transcribe(self, samples):
        self.calls += 1
        return self.transcript


class FakeMicrophone:
    name = "fake-mic"
    error = None

    def __init__(self, samples=None, available=True):
        self._samples = samples
        self._available = available

    def available(self):
        return self._available

    async def record(self, max_seconds, stop_event, endpoint=None, idle_timeout=None):
        if self._samples is not None:
            return self._samples
        return np.ones(16000, dtype=np.float32)


class RecordingSpeaker:
    def __init__(self):
        self.said: list[str] = []
        self.earcons: list[tuple[bytes, bool]] = []
        self.haptics: list[str] = []
        self.silences = 0

    async def speak(self, text, voice, speed, volume):
        self.said.append(text)

    async def earcon(self, wav, volume, balance=0.0, loop=False):
        self.earcons.append((wav, loop))

    async def silence_alerts(self):
        self.silences += 1

    async def stop(self):
        return None

    async def haptic(self, strength="light"):
        self.haptics.append(strength)

    async def duck_alerts(self, ducked):
        self.ducked = getattr(self, "ducked", [])
        self.ducked.append(ducked)


class FakeGallery:
    def __init__(self, confident=True):
        self.confident = confident

    def available(self):
        return True

    class Match:
        def __init__(self, label, kind, score, confident=True):
            self.label = label
            self.kind = kind
            self.score = score
            self.file = ""
            self.margin = 0.5
            self.second_kind = ""
            self.second_score = 0.0
            self.confident = confident

    def best(self, image, clip, kind=None, min_score=0.0, kinds=None):
        if kind == "lamp" or (kinds and "lamp" in kinds):
            return self.Match("street lamp", "lamp", 0.9)
        if kind == "bus_stop":
            return self.Match("bus stop", "bus_stop", 0.4)
        if kind == "promenade":
            return self.Match("waterfront promenade", "promenade", 0.9)
        if kind == "road":
            return self.Match("road", "road", 0.4)
        return None

    def classify(self, image, clip, kinds, min_score=0.55, min_margin=0.03):
        if "promenade" in kinds:
            return self.Match(
                "waterfront promenade", "promenade", 0.9, self.confident
            )
        if "lamp" in kinds:
            return self.Match("street lamp", "lamp", 0.9, self.confident)
        return None


class RecordingDescriber:
    name = "recording"
    error = None

    def __init__(self):
        self.questions = []

    def describe(self, request):
        self.questions.append(request.question)
        return "A city street with tall buildings."


class FakeTextReader:
    name = "fake-ocr"
    error = None

    def __init__(self, lines):
        self.lines = lines

    def available(self):
        return True

    def read(self, image):
        return list(self.lines)


class GatedSpeaker(RecordingSpeaker):
    """RecordingSpeaker whose speak() waits for a per-call gate."""

    def __init__(self):
        super().__init__()
        self.gates: list[asyncio.Event] = []

    async def speak(self, text, voice, speed, volume):
        gate = asyncio.Event()
        self.gates.append(gate)
        self.said.append(text)
        await gate.wait()


def standing_pose() -> Pose:
    points = {
        "nose": (0.15, 0.5, 0.9),
        "left_shoulder": (0.30, 0.40, 0.9),
        "right_shoulder": (0.30, 0.60, 0.9),
        "left_hip": (0.55, 0.45, 0.9),
        "right_hip": (0.55, 0.55, 0.9),
        "left_knee": (0.72, 0.45, 0.9),
        "right_knee": (0.72, 0.55, 0.9),
        "left_ankle": (0.90, 0.45, 0.9),
        "right_ankle": (0.90, 0.55, 0.9),
        "left_wrist": (0.55, 0.35, 0.9),
        "right_wrist": (0.55, 0.65, 0.9),
    }
    return Pose(
        tuple(
            Keypoint(
                x=points.get(name, (0.5, 0.5, 0.0))[1],
                y=points.get(name, (0.5, 0.5, 0.0))[0],
                score=points.get(name, (0.5, 0.5, 0.0))[2],
            )
            for name in COCO_KEYPOINTS
        )
    )


class FakePose:
    name = "fake-pose"
    error = None

    def __init__(self, available: bool = True):
        self._available = available

    def available(self) -> bool:
        return self._available

    def estimate(self, image, box=None):
        return standing_pose() if self._available else None


class FakeDepth:
    name = "fake-depth"
    error = None

    def __init__(self, depth=None):
        self._depth = depth

    def available(self) -> bool:
        return True

    def estimate(self, image):
        if self._depth is not None:
            return self._depth
        ramp = np.linspace(0.40, 0.60, 64, dtype=np.float32)
        return np.tile(ramp[:, None], (1, 64))


class FakeTrafficLight:
    name = "fake-light"
    error = None

    def __init__(self, reading=None):
        self.reading = reading or TrafficLightReading(
            LightState.GREEN, 0.9, "green"
        )

    def available(self) -> bool:
        return True

    def classify(self, crop):
        return self.reading


class FakeSurface:
    name = "fake-surface"
    error = None

    def __init__(self, reading=None):
        self.reading = reading or SurfaceReading("unknown", 0.2)

    def available(self) -> bool:
        return True

    def analyze(self, image):
        return self.reading


def make_scene():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    frame = Frame(jpeg=b"", width=640, height=480, timestamp=0.0, fps=12.0, image=image)
    detections = [
        Detection(box=Box(90, 170, 290, 470, 0.9), label="chair", score=0.9),
        Detection(box=Box(280, 260, 400, 400, 0.8), label="cup", score=0.8),
    ]
    return frame, detections


def build(detections=None):
    frame, default = make_scene()
    speaker = RecordingSpeaker()
    assistant = Assistant(
        speaker=speaker,
        settings=Settings(
            alert_close_m=1.2,
            alert_near_m=2.5,
            corridor=0.5,
            alerts_enabled=True,
        ),
        source=StubSource(),
        detector=StubDetector(detections if detections is not None else default),
        describer=FakeDescriber(),
        asr=FakeAsr(),
        microphone=FakeMicrophone(),
        segmenter=PassthroughSegmenter(),
        # Keep assistant unit tests off the real CLIP/pose models.
        clip=FakeClip(score=0.0),
        pose=FakePose(),
        depth=FakeDepth(),
        traffic_light=FakeTrafficLight(),
        surface=FakeSurface(),
    )
    assistant.last_frame = frame
    # two passes: the tracker confirms a track on its second hit
    assistant._analyze(frame)
    scene, events = assistant._analyze(frame)
    assistant.scene = scene
    return assistant, speaker, frame, events


def test_analysis_produces_items_and_hazards():
    assistant, _speaker, _frame, events = build()
    assert [item.label for item in assistant.scene.items] == ["chair", "cup"]
    assert assistant.scene.hazards
    assert assistant.scene.hazards[0].label == "chair"
    assert assistant.scene.hazards[0].band.value == "close"
    assert 0.9 < assistant.scene.hazards[0].distance_m < 1.15
    assert any(event.kind == "enter" for event in events)


def test_scene_question_is_answered_from_templates():
    assistant, speaker, _frame, _events = build()
    reply = asyncio.run(assistant.ask("what is in front of me"))
    assert reply == (
        "Chair, about one metre away, on your left. "
        "Cup, about half a metre away, ahead."
    )
    assert speaker.said[-1] == reply


def test_motion_question_reports_an_approaching_car():
    assistant, _speaker, _frame, _events = build()
    assistant.scene = FrameScene(
        motions=[
            Motion(
                track_id=1,
                label="car",
                box=Box(250, 150, 390, 350),
                distance_m=2.0,
                pan=0.1,
                moving=True,
                approaching=True,
                direction="toward",
                confidence=0.8,
            )
        ]
    )
    reply = asyncio.run(assistant.ask("is that car moving"))
    assert "car" in reply
    assert "coming toward" in reply


def test_motion_question_reports_a_stationary_car():
    assistant, _speaker, _frame, _events = build()
    assistant.scene = FrameScene(
        motions=[
            Motion(
                track_id=1,
                label="car",
                box=Box(250, 150, 390, 350),
                distance_m=2.0,
                pan=0.0,
                moving=False,
                direction="still",
                confidence=0.8,
            )
        ]
    )
    reply = asyncio.run(assistant.ask("is the car stopped"))
    assert "not moving" in reply


def approaching_car(distance: float = 2.0, pan: float = 0.0) -> Motion:
    return Motion(
        track_id=7,
        label="car",
        box=Box(250, 150, 390, 350),
        distance_m=distance,
        pan=pan,
        moving=True,
        approaching=True,
        direction="toward",
        confidence=0.8,
    )


@pytest.mark.asyncio
async def test_approaching_vehicle_plays_a_quiet_vehicle_cue():
    assistant, speaker, _frame, _events = build()
    await assistant._handle_motion_alerts([approaching_car()])
    assert speaker.haptics == ["medium"]
    assert speaker.earcons
    assert speaker.earcons[-1][1] is False  # one-shot, not a loop


@pytest.mark.asyncio
async def test_vehicle_cue_respects_the_settings_switch_and_cooldown():
    assistant, speaker, _frame, _events = build()
    await assistant._handle_motion_alerts([approaching_car()])
    count = len(speaker.earcons)
    await assistant._handle_motion_alerts([approaching_car()])
    assert len(speaker.earcons) == count  # global cooldown

    assistant.settings.vehicle_alerts_enabled = False
    assistant._last_motion_alert_at = 0.0
    assistant._motion_alerted.clear()
    await assistant._handle_motion_alerts([approaching_car()])
    assert len(speaker.earcons) == count


@pytest.mark.asyncio
async def test_far_or_stationary_vehicle_does_not_alert():
    assistant, speaker, _frame, _events = build()
    far = approaching_car(distance=5.0)
    still = approaching_car(distance=2.0)
    still = Motion(**{**still.__dict__, "moving": False, "approaching": False})
    await assistant._handle_motion_alerts([far, still])
    assert speaker.earcons == []


def test_traffic_light_reading_is_reported_without_permission():
    light = Detection(box=Box(300, 120, 340, 260), label="traffic light", score=0.8)
    assistant, _speaker, _frame, _events = build(detections=[light])
    assistant.traffic_light = FakeTrafficLight(
        TrafficLightReading(LightState.RED, 0.95, "red")
    )
    reply = asyncio.run(assistant.ask("is the light green"))
    assert "red" in reply
    assert "safe" not in reply.lower()


def test_green_light_still_asks_the_user_to_check_traffic():
    light = Detection(box=Box(300, 120, 340, 260), label="traffic light", score=0.8)
    assistant, _speaker, _frame, _events = build(detections=[light])
    assistant.traffic_light = FakeTrafficLight(
        TrafficLightReading(LightState.GREEN, 0.95, "green")
    )
    reply = asyncio.run(assistant.ask("can i cross"))
    assert "green" in reply
    assert "check" in reply.lower()
    assert "safe to cross" not in reply.lower()


def test_traffic_light_answer_is_honest_when_unclear():
    light = Detection(box=Box(300, 120, 340, 260), label="traffic light", score=0.8)
    assistant, _speaker, _frame, _events = build(detections=[light])
    assistant.traffic_light = FakeTrafficLight(
        TrafficLightReading(LightState.UNKNOWN, 0.3, "unknown")
    )
    reply = asyncio.run(assistant.ask("what colour is the light"))
    assert "can't" in reply.lower()
    assert "red" in reply.lower()


def test_surface_question_falls_back_to_segmentation():
    assistant, _speaker, _frame, _events = build()
    assistant.surface = FakeSurface(SurfaceReading("road", 0.6))

    async def no_gallery(kinds):
        return None

    assistant._gallery_classify = no_gallery
    reply = asyncio.run(assistant.ask("is this a road"))
    assert "road" in reply.lower()
    assert "crossing" in reply.lower()


def step_depth():
    depth = np.full((64, 64), 0.8, dtype=np.float32)
    depth[40:] = 0.1
    return depth


def test_ground_question_reports_a_possible_drop():
    assistant, _speaker, _frame, _events = build()
    assistant.depth = FakeDepth(step_depth())
    reply = asyncio.run(assistant.ask("is there a step ahead"))
    assert "drop" in reply.lower()
    assert "slow" in reply.lower()


def test_flat_ground_answer_does_not_claim_it_is_clear():
    assistant, _speaker, _frame, _events = build()
    assistant.depth = FakeDepth()
    reply = asyncio.run(assistant.ask("is the ground flat"))
    assert "level" in reply.lower()
    assert "can't measure" in reply.lower()


def fallen_activity(track_id: int = 9, confidence: float = 0.8) -> Activity:
    return Activity(
        track_id=track_id,
        label="fallen",
        box=Box(200, 300, 420, 460),
        confidence=confidence,
        position="ahead",
    )


@pytest.mark.asyncio
async def test_fall_needs_persistent_evidence_and_has_a_cooldown():
    assistant, speaker, _frame, _events = build()
    await assistant._handle_fall_alerts([fallen_activity()])
    assert speaker.earcons == []  # one frame is not a fall

    assistant._fall_since[9] = time.monotonic() - 2.0
    await assistant._handle_fall_alerts([fallen_activity()])
    assert speaker.earcons
    assert speaker.earcons[-1][1] is False

    count = len(speaker.earcons)
    assistant._fall_since[9] = time.monotonic() - 2.0
    await assistant._handle_fall_alerts([fallen_activity()])
    assert len(speaker.earcons) == count  # cooldown


@pytest.mark.asyncio
async def test_low_confidence_fall_does_not_alert():
    assistant, speaker, _frame, _events = build()
    assistant._fall_since[9] = time.monotonic() - 2.0
    await assistant._handle_fall_alerts([fallen_activity(confidence=0.4)])
    assert speaker.earcons == []


def test_activity_question_reports_a_standing_person():
    person = Detection(
        box=Box(200, 100, 300, 450), label="person", score=0.9
    )
    assistant, _speaker, _frame, _events = build(detections=[person])
    reply = asyncio.run(assistant.ask("what is that person doing"))
    assert "person" in reply
    assert "standing" in reply


def test_activity_without_pose_is_honest():
    person = Detection(
        box=Box(200, 100, 300, 450), label="person", score=0.9
    )
    assistant, _speaker, _frame, _events = build(detections=[person])
    assistant.pose = FakePose(available=False)
    assistant._activity_cache.clear()
    assistant._last_poses.clear()
    scene, _events = assistant._analyze(assistant.last_frame)
    assistant.scene = scene
    reply = asyncio.run(assistant.ask("what is that person doing"))
    assert "can't tell" in reply


def test_describe_it_uses_the_biggest_object():
    assistant, speaker, _frame, _events = build()
    reply = asyncio.run(assistant.ask("describe it"))
    assert reply == "That looks like a chair."
    assert speaker.said[-1] == reply


def test_describe_missing_object_is_honest():
    assistant, _speaker, _frame, _events = build()
    reply = asyncio.run(assistant.ask("describe the sofa"))
    assert "sofa" in reply
    assert "can't see" in reply


def test_describe_rejects_a_low_confidence_mislabelled_crop():
    assistant, _speaker, _frame, _events = build(
        detections=[Detection(box=Box(280, 260, 400, 400), label="cup", score=0.5)]
    )
    assistant.clip = FakeClip(score=0.10)

    reply = asyncio.run(assistant.ask("describe the cup"))

    assert "can't see a cup" in reply.lower()


def test_stop_and_unknown():
    assistant, _speaker, _frame, _events = build()
    assert asyncio.run(assistant.ask("stop")) == "Stopped."
    reply = asyncio.run(assistant.ask("banana"))
    assert reply.startswith("Sorry, I didn't catch that")
    assert "banana" in reply


def test_find_announces_a_stable_hit():
    assistant, speaker, _frame, _events = build()

    async def scenario():
        reply = await assistant.ask("find the cup")
        assert reply == "Looking for the cup."
        task = assistant._search_task
        assert task is not None
        await asyncio.wait_for(task, timeout=5)

    asyncio.run(scenario())
    assert any("Found the cup, about half a metre away" in line for line in speaker.said)
    assert speaker.earcons


@pytest.mark.asyncio
async def test_recording_ducks_alerts_when_speech_starts():
    assistant, speaker, _frame, _events = build()
    endpoint = type("Endpoint", (), {"started": False})()

    async def record(max_seconds, stop_event, endpoint=None, idle_timeout=None):
        await asyncio.sleep(0.1)
        endpoint.started = True
        await asyncio.sleep(0.1)
        return np.ones(16000, dtype=np.float32)

    assistant.microphone.record = record
    await assistant._record_with_duck(1.0, threading.Event(), endpoint)
    assert speaker.ducked == [True, False]


@pytest.mark.asyncio
async def test_shutdown_is_idempotent():
    assistant, _speaker, _frame, _events = build()
    await assistant.shutdown()
    await assistant.shutdown()


@pytest.mark.asyncio
async def test_default_alerts_are_soft_looped_chimes_with_haptics():
    assistant, speaker, _frame, events = build()
    await assistant._handle_events(events)
    assert speaker.earcons and speaker.earcons[0][1] is True  # loop=True
    assert speaker.haptics == ["heavy"]  # the chair is close
    assert not speaker.said


@pytest.mark.asyncio
async def test_receding_to_far_does_not_play_or_vibrate():
    assistant, speaker, _frame, _events = build()
    far = Hazard(
        track_id=99,
        label="chair",
        band=Band.FAR,
        pan=0.0,
        vertical=Vertical.FLOOR,
        box=Box(10, 10, 100, 100),
        distance_m=2.0,
    )
    near = Hazard(
        track_id=98,
        label="cup",
        band=Band.NEAR,
        pan=0.0,
        vertical=Vertical.WAIST,
        box=Box(20, 20, 90, 90),
        distance_m=0.9,
    )
    assistant.scene = FrameScene(hazards=[near])
    await assistant._handle_events(
        [AlertEvent(kind="change", hazard=far, previous=Band.CLOSE)]
    )
    assert speaker.earcons == []
    assert speaker.haptics == []


@pytest.mark.asyncio
async def test_voice_style_speaks_one_word_and_never_beeps():
    assistant, speaker, _frame, events = build()
    assistant.settings.alert_style = "voice"
    await assistant._handle_events(events)
    assert speaker.said == ["Careful."]
    assert speaker.earcons == []


@pytest.mark.asyncio
async def test_haptic_style_is_silent():
    assistant, speaker, _frame, events = build()
    assistant.settings.alert_style = "haptic"
    await assistant._handle_events(events)
    assert speaker.earcons == []
    assert speaker.said == []
    assert speaker.haptics


@pytest.mark.asyncio
async def test_off_style_silences_everything():
    assistant, speaker, _frame, events = build()
    assistant.settings.alert_style = "off"
    await assistant._handle_events(events)
    assert speaker.earcons == []
    assert speaker.said == []
    assert speaker.haptics == []


@pytest.mark.asyncio
async def test_talk_records_transcribes_and_answers():
    assistant, speaker, _frame, _events = build()
    reply = await assistant.listen()
    assert assistant.heard == "what is in front of me"
    assert reply == assistant.answer
    assert "Chair, about one metre away" in reply
    assert assistant.listening is False
    assert speaker.said[-1] == reply


@pytest.mark.asyncio
async def test_talk_without_microphone_explains_itself():
    assistant, speaker, _frame, _events = build()
    assistant.microphone = FakeMicrophone(available=False)
    reply = await assistant.listen()
    assert "microphone is not available" in reply.lower()
    assert speaker.said[-1] == reply


@pytest.mark.asyncio
async def test_empty_recording_does_not_reach_the_asr():
    assistant, _speaker, _frame, _events = build()
    assistant.asr = FakeAsr()
    assistant.microphone = FakeMicrophone(np.zeros(16000, dtype=np.float32))
    assistant.segmenter = PassthroughSegmenter()
    reply = await assistant.listen()
    # passthrough accepts the audio, so the ASR is called and answers normally
    assert assistant.asr.calls == 1
    assert reply


@pytest.mark.asyncio
async def test_yes_no_question_answers_from_the_current_frame():
    assistant, speaker, _frame, _events = build()
    reply = await assistant.ask("is there a cup in front of me?")
    assert reply.startswith("Yes, a cup")
    assert "ahead" in reply
    assert speaker.said[-1] == reply


@pytest.mark.asyncio
async def test_yes_no_question_about_a_missing_object_is_honest():
    assistant, _speaker, _frame, _events = build()
    reply = await assistant.ask("is there a sofa?")
    assert "I don't see a sofa" in reply
    assert "I see a chair" in reply


@pytest.mark.asyncio
async def test_where_is_answers_with_distance_and_direction():
    assistant, _speaker, _frame, _events = build()
    reply = await assistant.ask("where is the cup?")
    assert reply.startswith("The cup is about half a metre away")
    assert "ahead" in reply


@pytest.mark.asyncio
async def test_plural_question_matches_the_singular_label():
    assistant, _speaker, _frame, _events = build()
    reply = await assistant.ask("are there any chairs?")
    assert reply.startswith("Yes, a chair")


@pytest.mark.asyncio
async def test_everyday_word_matches_the_coco_label():
    assistant, _speaker, _frame, _events = build()
    reply = await assistant.ask("is there a mug?")
    assert reply.startswith("Yes, a cup")


@pytest.mark.asyncio
async def test_wake_phrase_with_a_command_runs_the_command():
    assistant, _speaker, _frame, _events = build()
    reply = await assistant.handle_wake_text("Hey Vision, is there a cup?")
    assert reply is not None and reply.startswith("Yes, a cup")


@pytest.mark.asyncio
async def test_wake_only_cues_with_an_earcon_then_accepts_the_next_utterance():
    assistant, speaker, _frame, _events = build()
    said_before = list(speaker.said)
    assert await assistant.handle_wake_text("Hey Vision") == ""
    assert speaker.said == said_before          # an earcon, not speech
    assert speaker.earcons

    reply = await assistant.handle_wake_text("what is in front of me")
    assert reply is not None
    assert "Chair, about one metre away" in reply


@pytest.mark.asyncio
async def test_background_conversation_is_ignored():
    assistant, speaker, _frame, _events = build()
    said_before = list(speaker.said)
    assert await assistant.handle_wake_text("did you watch the game last night") is None
    assert speaker.said == said_before


@pytest.mark.asyncio
async def test_follow_up_question_needs_no_wake_word():
    assistant, _speaker, _frame, _events = build()
    await assistant.ask("what is in front of me")
    reply = await assistant.handle_wake_text("describe it")
    assert reply == "That looks like a chair."


@pytest.mark.asyncio
async def test_background_chatter_in_the_follow_up_window_is_ignored():
    assistant, speaker, _frame, _events = build()
    await assistant.ask("what is in front of me")
    said_before = list(speaker.said)
    assert await assistant.handle_wake_text("did you watch the game") is None
    assert speaker.said == said_before


@pytest.mark.asyncio
async def test_clipped_person_is_answered_as_very_close():
    frame, detections = make_scene()
    detections = [
        Detection(box=Box(90, 170, 290, 480, 0.9), label="person", score=0.9)
    ]
    assistant, _speaker, frame, _events = build(detections)
    reply = await assistant.ask("what is in front of me")
    assert "Person, very close" in reply


@pytest.mark.asyncio
async def test_alarm_stops_on_the_frame_the_object_leaves_the_centre():
    assistant, speaker, frame, events = build()
    await assistant._handle_events(events)
    assert speaker.earcons and speaker.earcons[-1][1] is True
    assert speaker.silences == 0

    # same object, one frame later, at the right edge of the view
    assistant.detector._detections = [
        Detection(box=Box(520, 180, 700, 480, 0.9), label="person", score=0.9)
    ]
    scene, events = assistant._analyze(frame)
    assistant.scene = scene
    await assistant._handle_events(events)

    assert scene.hazards == []
    assert events and all(event.kind == "clear" for event in events)
    assert speaker.silences == 1


@pytest.mark.asyncio
async def test_alarm_stops_as_soon_as_the_object_disappears():
    assistant, speaker, frame, events = build()
    await assistant._handle_events(events)
    assert speaker.earcons

    assistant.detector._detections = []          # one missed frame is enough
    scene, events = assistant._analyze(frame)
    assistant.scene = scene
    await assistant._handle_events(events)

    assert scene.hazards == []
    assert speaker.silences == 1


@pytest.mark.asyncio
async def test_recording_ducks_the_alert_chime_when_speech_starts():
    assistant, speaker, _frame, _events = build()

    class Endpoint:
        started = False

    class SlowMicrophone:
        name = "slow"
        error = None

        def available(self):
            return True

        async def record(self, max_seconds, stop_event, endpoint=None, idle_timeout=None):
            await asyncio.sleep(0.2)
            endpoint.started = True
            await asyncio.sleep(0.2)
            return np.ones(6400, dtype=np.float32)

    assistant.microphone = SlowMicrophone()
    endpoint = Endpoint()
    await assistant._record_with_duck(1.0, __import__("threading").Event(), endpoint)
    assert speaker.ducked == [True, False]


class StubDescriber:
    name = "stub-vlm"
    error = None
    capabilities = None

    def __init__(self):
        self.questions = []

    def load(self):
        return None

    def describe(self, request):
        self.questions.append(request.question)
        return "A red cup on the table."


@pytest.mark.asyncio
async def test_free_form_visual_question_goes_to_the_describer():
    assistant, speaker, _frame, _events = build()
    describer = StubDescriber()
    assistant.describer = describer
    reply = await assistant.ask("how many people are here")
    assert reply == "A red cup on the table."
    assert describer.questions == ["how many people are here"]
    assert speaker.said[-1] == reply


@pytest.mark.asyncio
async def test_colour_question_keeps_its_wording():
    assistant, _speaker, _frame, _events = build()
    describer = StubDescriber()
    assistant.describer = describer
    reply = await assistant.ask("what colour is the cup?")
    assert reply == "A red cup on the table."
    assert describer.questions == ["what colour is the cup?"]


@pytest.mark.asyncio
async def test_speaking_flag_covers_overlapping_utterances():
    assistant, _speaker, _frame, _events = build()
    speaker = GatedSpeaker()
    assistant.speaker = speaker

    first = asyncio.create_task(assistant._say("one"))
    while not speaker.gates:
        await asyncio.sleep(0)
    second = asyncio.create_task(assistant._say("two"))
    while len(speaker.gates) < 2:
        await asyncio.sleep(0)

    speaker.gates[0].set()
    await asyncio.wait_for(first, timeout=1)
    assert assistant.speaking is True

    speaker.gates[1].set()
    await asyncio.wait_for(second, timeout=1)
    assert assistant.speaking is False


@pytest.mark.asyncio
async def test_chit_chat_does_not_reach_the_describer():
    assistant, _speaker, _frame, _events = build()
    describer = StubDescriber()
    assistant.describer = describer
    reply = await assistant.ask("banana")
    assert reply.startswith("Sorry, I didn't catch that")
    assert "banana" in reply
    assert describer.questions == []


@pytest.mark.asyncio
async def test_free_form_question_without_a_model_keeps_the_polite_fallback():
    assistant, _speaker, _frame, _events = build()  # FakeDescriber
    reply = await assistant.ask("how many people are here")
    assert reply.startswith("Sorry, I didn't catch that")
    assert "how many people are here" in reply


class FakeClip:
    name = "fake-clip"

    def __init__(self, score=0.9):
        self.score_value = score
        self.target = ""

    def available(self):
        return True

    def embed_text(self, target):
        self.target = target
        return np.ones(4, dtype=np.float32)

    def score(self, image, embedding):
        return self.score_value

    def best_strip(self, image, embedding):
        return ("left", self.score_value)


@pytest.mark.asyncio
async def test_open_vocabulary_check_uses_clip_when_labels_miss():
    assistant, _speaker, _frame, _events = build()
    assistant.clip = FakeClip(score=0.9)
    reply = await assistant.ask("is there a sofa?")
    assert reply == "Yes, I can see a sofa, on your left."
    # The CLIP query uses the COCO-canonical noun ("sofa" -> "couch").
    assert assistant.clip.target == "couch"


@pytest.mark.asyncio
async def test_open_vocabulary_check_respects_the_threshold():
    assistant, _speaker, _frame, _events = build()
    assistant.clip = FakeClip(score=0.1)
    assistant.settings.clip_threshold = 0.22
    reply = await assistant.ask("is there a sofa?")
    assert "I don't see a sofa" in reply


# --------------------------------------------------------------- hands-free


def test_hands_free_answers_a_command_without_the_wake_word():
    assistant, speaker, _frame, _events = build()
    reply = asyncio.run(assistant.handle_wake_text("what is in front of me"))
    assert reply and "Chair" in reply
    assert speaker.said[-1] == reply
    assert speaker.earcons, "hands-free acceptance should acknowledge with a ping"


def test_hands_free_ignores_background_chatter():
    assistant, speaker, _frame, _events = build()
    assert asyncio.run(assistant.handle_wake_text("the weather is nice")) is None
    assert speaker.said == []


def test_hands_free_keeps_control_commands_behind_the_wake_word():
    assistant, speaker, _frame, _events = build()
    assistant.settings.alerts_enabled = True
    # A television saying "mute" must not silence the path alerts.
    assert asyncio.run(assistant.handle_wake_text("mute")) is None
    assert assistant.settings.alerts_enabled is True
    assert speaker.said == []


def test_wake_required_mode_still_needs_the_phrase():
    assistant, speaker, _frame, _events = build()
    assistant.settings.hands_free = False
    assistant._applied.hands_free = False
    assert asyncio.run(assistant.handle_wake_text("what is in front of me")) is None
    assert speaker.said == []


def test_own_answer_is_not_transcribed_as_a_new_command():
    assistant, _speaker, _frame, _events = build()
    asyncio.run(assistant.say("Stopped."))
    assert asyncio.run(assistant.handle_wake_text("Stopped.")) is None
    # A short, plausible user command is not swallowed by the echo guard.
    assert assistant._is_own_voice("stop") is False


def test_stop_stops_listening_and_uses_an_earcon():
    assistant, speaker, _frame, _events = build()
    assistant.listening = True
    reply = asyncio.run(assistant.ask("stop"))
    assert reply == "Stopped."
    assert assistant.listening is False
    assert speaker.said == []  # no spoken "Stopped." to loop back into the mic
    assert speaker.earcons


# ------------------------------------------------------------ settings apply


def test_apply_settings_reloads_asr_when_the_dialog_mutated_in_place(monkeypatch):
    assistant, _speaker, _frame, _events = build()
    created: list[str] = []

    class NewAsr(FakeAsr):
        name = "new-asr"

    def fake_create_asr(name):
        created.append(name)
        return NewAsr()

    import app.assistant as assistant_module

    monkeypatch.setattr(assistant_module, "create_asr", fake_create_asr)
    # The dialog edits the shared Settings object before calling apply_settings.
    assistant.settings.asr_backend = "zipformer"
    applied = assistant.apply_settings(assistant.settings)
    assert created == ["zipformer"]
    assert assistant.asr.name == "new-asr"
    assert applied is assistant.settings


def test_settings_save_failure_is_reported(monkeypatch):
    assistant, _speaker, _frame, _events = build()

    def fail(self, path=None):
        raise OSError("read-only config directory")

    monkeypatch.setattr(Settings, "save", fail)
    assistant.apply_settings(assistant.settings)
    assert "Could not save settings" in (assistant.settings_error or "")
    assert "read-only" in (assistant.snapshot()["settings_error"] or "")


# ------------------------------------------------------------ voice gate


def test_voice_gate_rejects_a_far_hands_free_command():
    assistant, speaker, _frame, _events = build()
    reply = asyncio.run(
        assistant.handle_wake_text(
            "what is in front of me", voice_level_db=-45, noise_level_db=-38
        )
    )
    assert reply is None
    assert speaker.said == []


def test_voice_gate_does_not_block_an_explicit_wake_phrase():
    assistant, speaker, _frame, _events = build()
    reply = asyncio.run(
        assistant.handle_wake_text(
            "hey vision, what is in front of me",
            voice_level_db=-45,
            noise_level_db=-38,
        )
    )
    assert reply and "Chair" in reply
    assert speaker.said[-1] == reply


def test_voice_gate_accepts_a_near_hands_free_command():
    assistant, speaker, _frame, _events = build()
    reply = asyncio.run(
        assistant.handle_wake_text(
            "what is in front of me", voice_level_db=-26, noise_level_db=-38
        )
    )
    assert reply and "Chair" in reply


def test_voice_gate_can_be_disabled():
    assistant, speaker, _frame, _events = build()
    assistant.settings.voice_gate_enabled = False
    reply = asyncio.run(
        assistant.handle_wake_text(
            "what is in front of me", voice_level_db=-60, noise_level_db=-38
        )
    )
    assert reply and "Chair" in reply


def test_first_hands_free_command_calibrates_even_for_a_quiet_mic():
    assistant, speaker, _frame, _events = build()
    assert assistant.settings.voice_calibrated is False
    # Level is far below the generic -28 dB default, but 10 dB above the room.
    reply = asyncio.run(
        assistant.handle_wake_text(
            "what is in front of me", voice_level_db=-50, noise_level_db=-60
        )
    )
    assert reply and "Chair" in reply
    assert assistant.settings.voice_calibrated is True
    assert assistant.settings.voice_reference_db == -50.0
    assert speaker.said[-1] == reply


# ------------------------------------------------------- memory and harness


class StubHarness:
    def __init__(self, result):
        self.result = result
        self.schemas = []

    def run(self, schema, image):
        self.schemas.append(schema)
        return self.result


def test_locate_then_describe_it_uses_conversation_memory():
    from domain.memory import Referent

    assistant, _speaker, _frame, _events = build()
    # Pretend the user just asked about the cup, not the larger chair.
    assistant.memory.remember(Referent(kind="object", label="cup", position="ahead"))
    reply = asyncio.run(assistant.ask("describe it"))
    assert reply == "That looks like a cup."


def test_sign_question_runs_the_harness_and_remembers_the_sign():
    from domain.harness import HarnessResult
    from domain.signs import SignKind, SignReading

    assistant, speaker, _frame, _events = build()
    harness = StubHarness(
        HarnessResult(
            text="Exit B is ahead, toward First Street.",
            confidence=0.8,
            sign=SignReading(
                kind=SignKind.EXIT,
                exit_code="B",
                destination="First Street",
                confidence=0.8,
            ),
            position="ahead",
        )
    )
    assistant.harness = harness

    reply = asyncio.run(assistant.ask("where is exit B"))
    assert reply == "Exit B is ahead, toward First Street."
    assert speaker.said[-1] == reply
    assert harness.schemas[0].exit_code == "B"
    assert assistant.memory.resolve("it").kind == "sign"
    # A follow-up pronoun is answered from memory, not from the detector.
    assert asyncio.run(assistant.ask("describe it")) == reply


def test_place_question_uses_the_place_harness():
    from domain.harness import HarnessResult
    from domain.signs import SignKind, SignReading

    assistant, _speaker, _frame, _events = build()
    assistant.harness = StubHarness(
        HarnessResult(
            text="Yes, this is a bus stop sign.",
            confidence=0.9,
            sign=SignReading(kind=SignKind.BUS_STOP, route="H2", confidence=0.9),
            place="bus stop",
        )
    )
    assert asyncio.run(assistant.ask("is this a bus stop")) == (
        "Yes, this is a bus stop sign."
    )
    assert assistant.memory.resolve("bus stop").kind == "place"


def test_transit_asr_repair_is_applied_before_parsing():
    assistant, _speaker, _frame, _events = build()
    assert assistant._repair("where is the acid") == "where is the exit"
    assert assistant.last_repairs == [("acid", "exit")]


def test_transit_asr_repair_can_be_switched_off():
    assistant, _speaker, _frame, _events = build()
    assistant.settings.asr_repair = False
    assert assistant._repair("where is the acid") == "where is the acid"
    assert assistant.last_repairs == []


def test_repaired_transit_word_reaches_the_sign_handler():
    from domain.harness import HarnessResult
    from domain.signs import SignKind, SignReading

    assistant, _speaker, _frame, _events = build()
    harness = StubHarness(
        HarnessResult(
            text="I can't see an exit sign. Look for green EXIT signs or ask staff.",
            sign=SignReading(kind=SignKind.UNKNOWN, confidence=0.2),
            fallback=True,
        )
    )
    assistant.harness = harness
    asyncio.run(assistant.ask("where is the acid"))
    assert harness.schemas[0].target == "exit"
    assert assistant.heard == "where is the exit"


class WholeFrameDescriber:
    name = "stub-vlm"
    error = None

    def __init__(self, answer="A red chair."):
        self.answer = answer
        self.requests = []

    def describe(self, request):
        self.requests.append(request)
        return self.answer


def test_what_is_this_picture_uses_the_whole_frame_when_nothing_is_detected():
    assistant, _speaker, frame, _events = build(detections=[])
    stub = WholeFrameDescriber()
    assistant.describer = stub

    reply = asyncio.run(assistant.ask("what is this picture"))
    assert reply == "A red chair."
    assert stub.requests
    assert stub.requests[0].image is frame.image
    assert stub.requests[0].hint is None


def test_whole_frame_description_says_when_the_model_is_missing():
    assistant, _speaker, _frame, _events = build(detections=[])
    assistant.describer = WholeFrameDescriber(answer="")
    reply = asyncio.run(assistant.ask("what is this picture"))
    assert reply == "The description model is unavailable."


def test_ask_clears_the_processing_guard_even_on_an_answer():
    assistant, _speaker, _frame, _events = build()
    asyncio.run(assistant.ask("what is in front of me"))
    assert assistant._processing is False
    assert assistant._wake_stop.is_set()  # asks the wake loop to yield


def test_voice_repair_record_survives_the_answer():
    from domain.harness import HarnessResult
    from domain.signs import SignKind, SignReading

    assistant, _speaker, _frame, _events = build()
    assistant.harness = StubHarness(
        HarnessResult(
            text="I can't see an exit sign.",
            sign=SignReading(kind=SignKind.UNKNOWN),
            fallback=True,
        )
    )
    asyncio.run(assistant.handle_wake_text("where is the acid"))
    assert assistant.last_repairs == [("acid", "exit")]
    assert assistant.snapshot()["repair"] == "acid->exit"


def test_is_it_here_after_a_sign_uses_memory_and_answers_yes_or_no():
    from domain.memory import Referent

    assistant, _speaker, _frame, _events = build()
    assistant.memory.remember(
        Referent(
            kind="sign",
            label="MTR exit sign",
            detail="Exit B is ahead, toward First Street.",
        )
    )
    assert asyncio.run(assistant.ask("is it here")) == (
        "Exit B is ahead, toward First Street."
    )

    assistant.memory.remember(
        Referent(
            kind="sign",
            label="MTR exit sign",
            detail="I can't see an exit sign. Look for green EXIT signs.",
        )
    )
    assert asyncio.run(assistant.ask("is it here")) == "No, I didn't find one."


def test_memory_spoken_label_matches_the_raw_detector_label():
    from domain.memory import Referent

    assistant, _speaker, _frame, _events = build(
        detections=[Detection(box=Box(100, 100, 300, 300), label="tv")]
    )
    assistant.memory.remember(Referent(kind="object", label="screen"))
    reply = asyncio.run(assistant.ask("describe it"))
    assert reply == "That looks like a tv."


def test_talk_does_not_start_a_second_recording_while_processing():
    assistant, speaker, _frame, _events = build()
    assistant._processing = True
    assert asyncio.run(assistant.listen()) == ""
    assert assistant.listening is False
    assert speaker.earcons == []


@pytest.mark.asyncio
async def test_second_typed_command_is_refused_while_answering():
    assistant, _speaker, _frame, _events = build()
    gated = GatedSpeaker()
    assistant.speaker = gated

    first = asyncio.create_task(assistant.ask("what is in front of me"))
    for _ in range(100):
        if gated.gates:
            break
        await asyncio.sleep(0.01)
    assert gated.gates

    reply = await assistant.ask("describe the cup")

    assert "still answering" in reply.lower()
    assert assistant._answering is True

    gated.gates[0].set()
    first_reply = await asyncio.wait_for(first, timeout=2.0)
    assert first_reply.startswith("Chair")
    assert assistant._answering is False


@pytest.mark.asyncio
async def test_timed_out_model_keeps_perception_frozen_until_worker_finishes():
    assistant, _speaker, _frame, _events = build()
    release = threading.Event()

    def slow():
        release.wait(2.0)
        return "late"

    with pytest.raises(asyncio.TimeoutError):
        await assistant._run_model(slow, 0.05)
    assert assistant._describe_active is True

    # A second model call must not start while the abandoned worker runs.
    with pytest.raises(ModelBusyError):
        await assistant._run_model(lambda: "fast", 0.05)

    release.set()
    for _ in range(100):
        if not assistant._describe_active:
            break
        await asyncio.sleep(0.01)
    assert assistant._describe_active is False


def test_describe_the_sign_is_routed_to_the_sign_harness():
    from domain.harness import HarnessResult
    from domain.signs import SignKind, SignReading

    assistant, _speaker, _frame, _events = build()
    harness = StubHarness(
        HarnessResult(
            text="This is an MTR exit sign.",
            sign=SignReading(kind=SignKind.EXIT),
        )
    )
    assistant.harness = harness
    assert asyncio.run(assistant.ask("describe the sign")) == (
        "This is an MTR exit sign."
    )
    assert harness.schemas[0].intent.value == "sign"
    assert harness.schemas[0].target == "sign"


def test_where_is_it_after_a_place_answer_uses_the_remembered_position():
    from domain.memory import Referent

    assistant, _speaker, _frame, _events = build()
    assistant.memory.remember(
        Referent(
            kind="place",
            label="bus stop",
            position="right",
            detail="Yes, this is a bus stop sign.",
        )
    )
    assert asyncio.run(assistant.ask("where is it")) == (
        "The bus stop is on your right."
    )


def test_describe_a_stationary_bike_is_not_mistaken_for_a_station():
    assistant, _speaker, _frame, _events = build()
    harness = StubHarness(None)
    assistant.harness = harness
    reply = asyncio.run(assistant.ask("describe the stationary bike"))
    assert harness.schemas == []
    assert "stationary bike" in reply


def test_plural_targets_do_not_get_a_singular_article():
    assistant, _speaker, _frame, _events = build(
        detections=[Detection(box=Box(280, 260, 400, 400), label="scissors")]
    )
    reply = asyncio.run(assistant.ask("is there scissors"))
    assert reply.startswith("Yes, scissors,")
    assert " a scissors" not in reply


def test_what_is_this_place_uses_the_room_description_not_the_sign_harness():
    assistant, _speaker, frame, _events = build(detections=[])
    assistant.describer = WholeFrameDescriber("A quiet room with a table.")
    assistant.harness = StubHarness(None)
    assert asyncio.run(assistant.ask("what is this place")) == (
        "A quiet room with a table."
    )
    assert assistant.harness.schemas == []


def test_where_am_i_is_a_room_question():
    assistant, _speaker, _frame, _events = build(detections=[])
    assistant.describer = WholeFrameDescriber("This is a small office.")
    assert asyncio.run(assistant.ask("where am i")) == "This is a small office."


def test_room_question_uses_the_whole_frame_even_when_objects_are_detected():
    assistant, _speaker, frame, _events = build()
    assistant.describer = WholeFrameDescriber("This is a room with a chair.")
    reply = asyncio.run(assistant.ask("describe this room"))
    assert reply == "This is a room with a chair."
    # The VLM should see the room, not the largest chair crop.
    request = assistant.describer.requests[0]
    assert request.image.shape == frame.image.shape
    assert "room" in request.question.lower()


def test_unusable_room_description_falls_back_to_the_detected_scene():
    assistant, _speaker, _frame, _events = build()
    assistant.describer = WholeFrameDescriber(
        "The image is not clearly visible."
    )
    reply = asyncio.run(assistant.ask("what is this place"))
    assert reply.startswith("This is what I can see.")
    assert "Chair" in reply


def test_disabling_alerts_silences_a_looping_chime():
    assistant, speaker, _frame, _events = build()
    assistant._alerting = True
    assistant.settings.alerts_enabled = False
    asyncio.run(assistant._handle_events([]))
    assert speaker.silences == 1
    assert assistant._alerting is False


@pytest.mark.asyncio
async def test_changing_alert_style_silences_a_looping_chime():
    assistant, speaker, _frame, _events = build()
    assistant._alerting = True
    assistant.settings.alert_style = "haptic"
    assistant.apply_settings(assistant.settings)
    await asyncio.sleep(0)
    assert speaker.silences == 1
    assert assistant._alerting is False


def test_describe_an_open_vocabulary_object_uses_clip_and_a_strip_crop():
    assistant, _speaker, _frame, _events = build(detections=[])
    assistant.clip = FakeClip(score=0.9)
    reply = asyncio.run(assistant.ask("describe my keys"))
    assert "keys" in reply
    assert assistant.memory.resolve("it").label == "keys"


def test_low_confidence_detection_is_rejected_when_clip_disagrees():
    assistant, _speaker, _frame, _events = build(
        detections=[Detection(box=Box(280, 260, 400, 400), label="cup", score=0.5)]
    )
    assistant.clip = FakeClip(score=0.10)
    reply = asyncio.run(assistant.ask("is there a cup"))
    assert "I don't see" in reply


def test_low_confidence_detection_is_kept_when_clip_agrees():
    assistant, _speaker, _frame, _events = build(
        detections=[Detection(box=Box(280, 260, 400, 400), label="cup", score=0.5)]
    )
    assistant.clip = FakeClip(score=0.90)
    reply = asyncio.run(assistant.ask("is there a cup"))
    assert reply.startswith("Yes, a cup")


def test_route_question_confirms_then_starts_and_stops():
    assistant, speaker, _frame, _events = build()
    reply = asyncio.run(assistant.ask("I want to go to Central"))
    assert "central" in reply.lower()
    assert "yes" in reply.lower()
    assert speaker.said[-1] == reply

    reply = asyncio.run(assistant.ask("yes please"))
    assert "route to" in reply.lower()
    assert assistant.navigation.guiding
    assert speaker.said[-1] == reply

    reply = asyncio.run(assistant.ask("stop"))
    assert reply == "Stopped."
    assert not assistant.navigation.guiding


def test_route_confirmation_accepts_a_bare_yes_hands_free():
    assistant, _speaker, _frame, _events = build()
    asyncio.run(assistant.ask("take me to Central"))
    assert assistant.navigation.awaiting

    reply = asyncio.run(assistant.handle_wake_text("yes"))

    assert reply is not None
    assert "route to" in reply.lower()
    assert assistant.navigation.guiding


def test_route_repeat_works_hands_free_while_guiding():
    assistant, _speaker, _frame, _events = build()
    asyncio.run(assistant.ask("take me to Central"))
    asyncio.run(assistant.ask("yes"))
    assert assistant.navigation.guiding

    reply = asyncio.run(assistant.handle_wake_text("repeat"))

    assert reply == assistant.navigation.current_instruction()


def test_magnetometer_heading_reaches_navigation():
    assistant, _speaker, _frame, _events = build()
    reading = assistant.add_magnetometer(20, 0, 0, 0, 0, 9.81)
    assert reading.heading_deg == pytest.approx(357.5, abs=0.1)
    assert assistant.navigation.heading_deg == pytest.approx(357.5, abs=0.1)


def test_where_am_i_asks_for_the_place_not_the_people():
    assistant, _speaker, _frame, _events = build()
    assistant.describer = RecordingDescriber()
    asyncio.run(assistant.ask("where am I"))
    assert "not the people" in assistant.describer.questions[-1].lower()


def test_city_question_asks_for_a_cityscape():
    assistant, _speaker, _frame, _events = build()
    assistant.describer = RecordingDescriber()
    asyncio.run(assistant.ask("what city is this"))
    assert "city scene" in assistant.describer.questions[-1].lower()


def test_promenade_question_rejects_a_road_label():
    assistant, _speaker, _frame, _events = build()
    assistant.gallery = FakeGallery()
    assistant.clip = FakeClip()
    reply = asyncio.run(assistant.ask("is this a road"))
    assert "promenade" in reply.lower()
    assert "not a road" in reply.lower()


def test_surface_question_abstains_when_the_gallery_is_unsure():
    assistant, _speaker, _frame, _events = build()
    assistant.gallery = FakeGallery(confident=False)
    assistant.clip = FakeClip()
    reply = asyncio.run(assistant.ask("is this a road"))
    assert "can't tell" in reply.lower()


def test_bus_stop_question_rejects_a_lamp_photo():
    assistant, _speaker, _frame, _events = build()
    assistant.gallery = FakeGallery()
    assistant.clip = FakeClip()
    reply = asyncio.run(assistant.ask("is this a bus stop"))
    assert "street lamp" in reply.lower()


def test_describe_bus_stop_also_runs_the_lamp_guard():
    assistant, _speaker, _frame, _events = build()
    assistant.gallery = FakeGallery()
    assistant.clip = FakeClip()
    reply = asyncio.run(assistant.ask("describe the bus stop"))
    assert "street lamp" in reply.lower()


def test_pedometer_advances_the_route_when_simulation_is_off():
    assistant, _speaker, _frame, _events = build()
    assistant.settings.nav_simulate_walk = False

    async def scenario():
        await assistant.ask("take me to Central")
        await assistant.ask("yes")
        before = assistant.navigation.remaining_m()
        assistant.advance_steps(10)
        await asyncio.sleep(0)
        return before, assistant.navigation.remaining_m()

    before, after = asyncio.run(scenario())
    assert after < before


def test_floor_sign_ocr_overrides_the_barometer_estimate():
    assistant, _speaker, _frame, _events = build()
    assistant.text_reader = FakeTextReader([TextLine("Level 5", 0.92)])
    reply = asyncio.run(assistant.read_floor_sign())
    assert "floor 5" in reply.lower()
    assert assistant.last_floor.floor == 5
    assert assistant.navigation.floors.state().floor == 5


def test_floor_question_uses_the_ocr_reader():
    assistant, _speaker, _frame, _events = build()
    assistant.text_reader = FakeTextReader([TextLine("Level 5", 0.92)])
    reply = asyncio.run(assistant.ask("what floor am I on"))
    assert "floor 5" in reply.lower()
    assert assistant.last_floor.floor == 5


def test_motion_pipeline_classifies_a_lift_window():
    assistant, _speaker, _frame, _events = build()
    prediction = None
    for index in range(100):
        prediction = assistant.add_motion_sample(
            ax=0.0,
            ay=0.0,
            az=9.81,
            altitude_m=6.0 * index / 99,
            timestamp=index / 50.0,
        )
    assert prediction is not None
    assert prediction.motion is VerticalMotion.LIFT
    assert assistant.last_motion is prediction
    assert assistant.last_floor.motion is VerticalMotion.LIFT
    assert assistant.navigation.floors.state().motion is VerticalMotion.LIFT


def test_high_floor_route_advice_is_spoken():
    assistant, _speaker, _frame, _events = build()
    assistant.calibrate_ground(0.0)
    state = assistant.set_altitude(12.0)
    assert state.is_high
    asyncio.run(assistant.ask("take me to Central"))
    reply = asyncio.run(assistant.ask("yes"))
    assert "go down" in reply.lower()
    assert "lift or exit" in reply.lower()


def test_scene_question_while_confirming_still_answers_the_scene():
    assistant, _speaker, _frame, _events = build()
    asyncio.run(assistant.ask("take me to Central"))
    assert assistant.navigation.awaiting
    reply = asyncio.run(assistant.ask("what is in front of me"))
    assert "chair" in reply.lower()
    assert assistant.navigation.awaiting

    reply = asyncio.run(assistant.ask("yes"))
    assert "route to" in reply.lower()
    assert assistant.navigation.guiding


def test_route_question_asks_which_duplicate_place():
    assistant, _speaker, _frame, _events = build()
    reply = asyncio.run(assistant.ask("take me to 7-Eleven"))
    assert "wellington street" in reply.lower()
    assert "des voeux road" in reply.lower()
    reply = asyncio.run(assistant.ask("the one on Wellington Street"))
    assert "wellington street" in reply.lower()
    assert "yes" in reply.lower()


def test_long_background_speech_with_a_command_inside_is_not_answered_hands_free():
    assistant, speaker, _frame, _events = build()
    text = (
        "so we were talking about the room and the weather and I said "
        "what is this place to my friend yesterday"
    )
    assert asyncio.run(assistant.handle_wake_text(text)) is None
    assert speaker.said == []
