# Author: David Li, SISHK

"""Orchestration: camera -> detection -> hazards -> speech.

No Flet imports here. The UI subscribes with :meth:`Assistant.add_listener`
and supplies a :class:`Speaker` implementation for audio output.
"""

from __future__ import annotations

import asyncio
import copy
import re
import threading
import time
import traceback
from difflib import SequenceMatcher
from typing import Callable, Protocol

import numpy as np

from adapters.capture import Frame, FrameSource, create_source
from adapters.depth import create_depth_estimator
from adapters.detection import Tracker, YoloDetector, merge_detections
from adapters.detection.signs import SignDetector
from adapters.models import (
    DescribeRequest,
    Describer,
    DescriberError,
    create_describer,
)
from adapters.models.clip import ClipSearch
from adapters.models.gallery import ReferenceGallery
from adapters.models.rooms import RoomClassifier
from adapters.ocr import create_text_reader
from adapters.paths import assets_dir
from adapters.pose import MoveNetPose
from adapters.sensors import create_motion_classifier
from adapters.segmentation import create_surface_segmenter
from adapters.speech import (
    DEFAULT_VOICE,
    Asr,
    AsrError,
    Earcons,
    LiveEndpoint,
    Microphone,
    MicrophoneError,
    NullMicrophone,
    ParadeeTts,
    SpeechSegmenter,
    TtsError,
    create_asr,
    noise_floor_db,
    normalize_peak,
    rms_db,
    voice_is_near,
)
from adapters.traffic_light import create_traffic_light_classifier
from app.harness import ModelHarness
from domain import (
    Activity,
    AlertEvent,
    AlertStyle,
    Band,
    CameraModel,
    Detection,
    FrameScene,
    HazardMonitor,
    Intent,
    Motion,
    Referent,
    Request,
    Settings,
    ConversationMemory,
    describe_items,
    distance_speech,
    hands_free_intent,
    parse,
    repair_transcript,
    scene_items,
    schema_for,
    speakable,
    strip_wake_word,
)
from domain.distance import (
    band_from_distance,
    band_from_ratio,
    is_very_close,
    pan_of,
    position_word,
    size_ratio,
)
from domain.altitude import FloorState, pressure_to_altitude
from domain.depth import analyze_depth
from domain.heading import HeadingFilter, HeadingReading, heading_from_magnetometer
from domain.intents import (
    ROOM_PHRASES,
    asks_place_contents,
    looks_like_question,
    normalize,
)
from domain.rooms import (
    ROOM_SPECS,
    asks_room_contents,
    asks_room_identity,
    room_check_kind,
    room_conflict_words,
    room_kind_from_phrase,
    room_label,
)
from domain.lexicon import canonical_object
from domain.motion import (
    MotionPipeline,
    MotionPrediction,
    MotionSample,
    VerticalMotion,
)
from domain.kinematics import TrackHistory
from domain.pose import Pose, classify_pose
from domain.navigation import NavigationReply, NavigationSession
from domain.ocr import (
    answer_read_question,
    floor_from_lines,
    join_text,
    readable_lines,
)
from domain.steps import StepDetector
from domain.scene import canonical_target, surface_for
from domain.traffic_light import LightState


def _severity(band: Band) -> int:
    return {Band.FAR: 0, Band.NEAR: 1, Band.CLOSE: 2}[band]


class ModelBusyError(RuntimeError):
    """A previous long model call is still running after its timeout."""

HELP_TEXT = (
    "You can say: what is in front of me, is there a cup, where is the cup, "
    "describe it, find the cup, what does the sign say, is this a bus stop, "
    "where is exit B, take me to Central, what floor am I on, is this a road, "
    "alarm on or off, wake up on or off, is the alarm on, is wake up on, stop. "
    "You can also ask a question about what I can see, like what colour is "
    "the cup. This is an assistive aid; keep using your cane, guide dog or "
    "human guide."
)
UNKNOWN_TEXT = "Sorry, I didn't catch that. Try: what is in front of me."
SAFETY_TEXT = (
    "Vision assist is an aid. It does not replace a cane, a guide dog or a "
    "human guide."
)
NO_MODEL_TEXT = "The description model is unavailable."


class Speaker(Protocol):
    """Audio output port. Implemented by the UI layer."""

    async def speak(self, text: str, voice: str, speed: float, volume: float) -> None: ...

    async def earcon(
        self, wav: bytes, volume: float, balance: float = 0.0, loop: bool = False
    ) -> None: ...

    async def silence_alerts(self) -> None: ...

    async def stop(self) -> None: ...

    async def haptic(self, strength: str = "light") -> None: ...

    async def duck_alerts(self, ducked: bool) -> None: ...


class NullSpeaker:
    """No-op speaker for headless tests and the web build."""

    async def speak(self, text: str, voice: str, speed: float, volume: float) -> None:
        return None

    async def earcon(
        self, wav: bytes, volume: float, balance: float = 0.0, loop: bool = False
    ) -> None:
        return None

    async def silence_alerts(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def haptic(self, strength: str = "light") -> None:
        return None

    async def duck_alerts(self, ducked: bool) -> None:
        return None


class Assistant:
    PERCEPTION_INTERVAL = 0.15
    SEARCH_TIMEOUT = 12.0
    SEARCH_TICK = 0.25
    SEARCH_HITS = 2
    # A command is short. Capping wake capture stops background conversation
    # from becoming a 15-second ASR hallucination.
    WAKE_MAX_SECONDS = 8.0
    WAKE_SILENCE_SECONDS = 0.9
    # A bare hands-free command is a short question. Longer room chatter can
    # contain "what is this place" by accident; do not answer the TV.
    HANDS_FREE_MAX_WORDS = 18
    # Vehicle kinematics alert: only approaching vehicles inside the corridor,
    # and only beyond the hazard close band (that band already has its own
    # chime). Cooldowns stop a passing car from retriggering every frame.
    VEHICLE_LABELS = frozenset(
        {"car", "bus", "truck", "motorcycle", "bicycle"}
    )
    VEHICLE_ALERT_M = 3.0
    VEHICLE_ALERT_COOLDOWN = 4.0
    VEHICLE_ALERT_GLOBAL_COOLDOWN = 2.0
    # Fall alert: persistent pose evidence, not a single frame. The person must
    # look fallen for this long, and each track alerts at most once per window.
    FALL_CONFIDENCE = 0.60
    FALL_PERSIST_SECONDS = 1.5
    FALL_COOLDOWN = 30.0
    # Detector boxes below this score are answered with a hedge ("It could
    # be...") unless CLIP strongly confirms the crop.
    UNCERTAIN_SCORE = 0.60
    # Request-time zoomed tile scan for small/far objects. The whole frame is
    # 640 input already, so small objects are only a few pixels; overlapping
    # tiles are letterboxed to the same size, making them several times larger.
    FINE_SCAN_MIN_CONFIDENCE = 0.18
    FINE_SCAN_CONFIDENCE_FACTOR = 0.65

    def __init__(
        self,
        speaker: Speaker | None = None,
        settings: Settings | None = None,
        source: FrameSource | None = None,
        detector: YoloDetector | None = None,
        describer: Describer | None = None,
        tts: ParadeeTts | None = None,
        asr: Asr | None = None,
        microphone: Microphone | None = None,
        segmenter: SpeechSegmenter | None = None,
        clip: ClipSearch | None = None,
        pose: MoveNetPose | None = None,
        depth=None,
        traffic_light=None,
        surface=None,
    ) -> None:
        self.settings = (settings or Settings.load()).normalized()
        # Snapshot of the settings that are actually in force. The UI edits
        # its Settings object in place before calling apply_settings(), so
        # comparing against self.settings would always see "no change" and
        # silently skip reloading the ASR/describer or restarting the wake
        # loop. Compare against this snapshot instead.
        self._applied = copy.copy(self.settings)
        self.settings_error: str | None = None
        self._last_hands_free_text = ""
        self._last_hands_free_at = 0.0
        self._last_spoken = ""
        self._last_spoken_at = 0.0
        # Last measured levels, for the Settings calibration button and the
        # status panel. None until the first utterance.
        self.last_voice_db: float | None = None
        self.last_noise_db: float | None = None
        self.last_voice_distance_m: float | None = None
        self.last_voice_near = True
        # Level of the last utterance the user actually initiated (wake phrase,
        # Talk press, or a hands-free command that passed the gate). Calibration
        # uses this, so a passing conversation cannot recalibrate the gate.
        self.last_user_db: float | None = None
        self.source = source or create_source(self.settings.camera_index)
        self.detector = detector or YoloDetector(confidence=self.settings.confidence)
        self.describer = describer or create_describer(self.settings.describer)
        self.tts = tts or ParadeeTts()
        self.earcons = Earcons()
        self.speaker: Speaker = speaker or NullSpeaker()
        self.asr = asr or create_asr(self.settings.asr_backend)
        self.microphone = microphone or NullMicrophone(
            "Microphone is created by the UI (flet-audio-recorder needs a Page)."
        )
        self.segmenter = segmenter or SpeechSegmenter()
        self.clip = clip or ClipSearch(threshold=self.settings.clip_threshold)
        self.pose = pose or MoveNetPose()
        self.depth = depth or create_depth_estimator()
        self.traffic_light = traffic_light or create_traffic_light_classifier()
        self.surface = surface or create_surface_segmenter()
        self.track_history = TrackHistory()
        self._last_poses: dict[int, Pose] = {}
        self._activity_cache: dict[int, Activity] = {}
        self._pose_at = 0.0
        self.gallery = ReferenceGallery()
        self.room_classifier = RoomClassifier()
        # Conversation memory resolves "it"/"there" to what the user last asked
        # about; the harness coordinates the sign/place model loop.
        self.memory = ConversationMemory()
        self.signs = SignDetector()
        self.text_reader = create_text_reader(self.settings.ocr_backend)
        self.harness = ModelHarness(
            clip=self.clip,
            describer=self.describer,
            signs=self.signs,
            clip_threshold=self.settings.clip_threshold,
            text_reader=self.text_reader,
        )
        self.navigation = NavigationSession.from_file(
            assets_dir() / "navigation" / "hk_central.json",
            speed_mps=self.settings.nav_speed_mps,
            floor_height_m=self.settings.nav_floor_height_m,
            high_floor=self.settings.nav_high_floor,
        )
        self.motion = MotionPipeline(
            create_motion_classifier(self.settings.motion_backend)
        )
        self.last_motion = self.motion.last
        self.heading_filter = HeadingFilter()
        self.last_heading: HeadingReading | None = None
        self.steps = StepDetector()
        self._nav_last_tick = time.monotonic()
        self.last_floor = self.navigation.floors.state()
        self.last_repairs: list[tuple[str, str]] = []
        self.last_harness = None

        self.tracker = Tracker()
        self.camera = self._camera_from(self.settings)
        self.monitor = HazardMonitor(
            camera=self.camera,
            corridor=self.settings.corridor,
            min_size_ratio=self.settings.min_size_ratio,
            close_m=self.settings.alert_close_m,
            near_m=self.settings.alert_near_m,
        )
        self.scene = FrameScene()
        self.status = "starting"
        self.answer = ""
        self.heard = ""
        self.listening = False
        self.last_frame: Frame | None = None
        self.speaking = False
        self._speaking_count = 0
        self._record_stop = threading.Event()
        self._wake_stop = threading.Event()
        self._wake_paused = threading.Event()
        self._await_command_until = 0.0
        self._speech_cooldown_until = 0.0
        self._describe_active = False
        self._warming = False
        # True while an utterance is being recognised/answered. The wake loop
        # must not open the microphone during this gap (listening has already
        # gone false, speaking starts only when the answer is synthesised).
        self._processing = False
        self._wake_notice: str | None = None

        self._tasks: list[asyncio.Task] = []
        self._wake_task: asyncio.Task | None = None
        self._search_task: asyncio.Task | None = None
        self._alerting = False
        self._listeners: list[Callable[[], None]] = []
        self._search_generation = 0
        self._motion_alerted: dict[int, float] = {}
        self._last_motion_alert_at = 0.0
        # A fall is only announced after the *same* track stays fallen for a
        # while; one bad pose frame must never trigger an alarm.
        self._fall_since: dict[int, float] = {}
        self._fall_alerted: dict[int, float] = {}
        self._last_fall_alert_at = 0.0
        # True while an ask() body is running. The wake loop is already gated by
        # _processing, but the typed box and quick buttons can be pressed twice.
        self._answering = False

    # ------------------------------------------------------------------ wiring

    @staticmethod
    def _camera_from(settings: Settings) -> CameraModel:
        return CameraModel(
            height_m=settings.camera_height_m,
            pitch_deg=settings.camera_pitch_deg,
            hfov_deg=settings.camera_hfov_deg,
            scale=settings.distance_scale,
        )

    def add_listener(self, callback: Callable[[], None]) -> None:
        self._listeners.append(callback)

    def _notify(self) -> None:
        for callback in list(self._listeners):
            try:
                callback()
            except Exception:  # pragma: no cover - a broken listener must not stop us
                traceback.print_exc()

    @property
    def model_error(self) -> str | None:
        return self.detector.error or self.describer.error

    # -------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        self.status = "loading detector"
        self._notify()
        try:
            await asyncio.to_thread(self.detector.load)
        except Exception as exc:
            self.status = f"detector unavailable: {exc}"
        else:
            self.status = f"detector {self.detector.name}"
        self.source.start()
        # Close the startup race: the wake task may be scheduled before
        # _warm_models() sets this flag, otherwise it can open the microphone
        # while the greeting/ASR is still loading.
        self._warming = True
        self._tasks.append(asyncio.create_task(self._perception_loop()))
        self._tasks.append(asyncio.create_task(self._warm_models()))
        if self.settings.wake_enabled and self.microphone.available():
            self._wake_task = asyncio.create_task(self._wake_loop())
            self._tasks.append(self._wake_task)
        self._notify()

    async def _warm_models(self, greet: bool = True) -> None:
        """Warm the voice and ASR, then say the greeting. The VLM loads lazily.

        The greeting waits until the startup models (detector, TTS, ASR) are
        loaded so "ready" is truthful. OCR/CLIP/VLM still load lazily because
        most interactions do not need them and loading them all up front makes
        startup much slower on a busy CPU.
        """
        started = time.perf_counter()
        self._warming = True
        self.status = "loading voice…"
        self._notify()
        try:
            await asyncio.to_thread(self.tts.warm_up)
            print(f"[startup] tts {time.perf_counter() - started:.1f}s", flush=True)
        except Exception as exc:
            traceback.print_exc()

        self.status = "loading speech recognition…"
        self._notify()

        def _load_asr() -> None:
            self.asr.load()

        try:
            await asyncio.to_thread(_load_asr)
        except Exception as exc:
            traceback.print_exc()
        print(f"[startup] asr {time.perf_counter() - started:.1f}s", flush=True)

        self._warming = False
        self.status = "ready"
        self._notify()

        if greet and self.settings.greet_enabled:
            # Fire and forget: the audio service can take a moment to load.
            asyncio.create_task(self._say("Hi, Vision Assistance is ready."))
            print(
                f"[startup] greeting queued after "
                f"{time.perf_counter() - started:.1f}s",
                flush=True,
            )

    async def shutdown(self) -> None:
        self.stop_listening()
        self._wake_stop.set()
        for task in self._tasks:
            task.cancel()
        self._tasks.clear()
        self._cancel_search()
        close_asr = getattr(self.asr, "close", None)
        if callable(close_asr):
            try:
                close_asr()
            except Exception:  # pragma: no cover - worker already gone
                traceback.print_exc()
        close_describer = getattr(self.describer, "close", None)
        if callable(close_describer):
            try:
                close_describer()
            except Exception:  # pragma: no cover - worker already gone
                traceback.print_exc()
        self.source.stop()
        await self.speaker.stop()

    # -------------------------------------------------------------- perception

    def _analyze(self, frame: Frame) -> tuple[FrameScene, list[AlertEvent]]:
        """Blocking: detector + tracker + hazard policy. Run in a thread."""
        image = frame.image
        if image is None:
            return FrameScene(timestamp=time.monotonic()), []
        self.detector.confidence = self.settings.confidence
        detections = self.detector.detect(image)
        # Only tracks seen in *this* frame may keep the alarm on. A missed
        # frame means the object is gone or out of view; waiting for the
        # tracker's miss counter (5 frames) made the chime linger.
        tracks = [
            track
            for track in self.tracker.update(detections)
            if track.confirmed and track.misses == 0
        ]
        now = time.monotonic()
        ego_moving = self.last_motion.motion in {
            VerticalMotion.WALK,
            VerticalMotion.STAIRS_UP,
            VerticalMotion.STAIRS_DOWN,
            VerticalMotion.ESCALATOR,
        }
        motions = self.track_history.update(
            tracks,
            frame.width,
            frame.height,
            self.camera,
            now=now,
            ego_moving=ego_moving,
        )
        activities = self._analyze_activities(tracks, frame, now)
        events = self.monitor.update(
            tracks, frame.width, frame.height, now=now
        )
        items = scene_items(
            detections,
            frame.width,
            frame.height,
            camera=self.camera,
            surface_height_m=self.settings.surface_height_m,
            min_ratio=self.settings.min_size_ratio,
        )
        scene = FrameScene(
            detections=detections,
            hazards=self.monitor.hazards,
            items=items,
            motions=motions,
            activities=activities,
            timestamp=now,
        )
        return scene, events

    def _analyze_activities(
        self, tracks: list, frame: Frame, now: float
    ) -> list[Activity]:
        """Run pose rules on at most two people, at ~3 Hz."""
        people = [track for track in tracks if track.label == "person"][:2]
        if not people or not self.pose.available() or frame.image is None:
            self._activity_cache.clear()
            self._last_poses.clear()
            return []
        if now - self._pose_at >= 0.30:
            self._pose_at = now
            for track in people:
                try:
                    pose = self.pose.estimate(frame.image, track.box)
                except Exception:  # pragma: no cover - model/IO failure
                    traceback.print_exc()
                    pose = None
                if pose is None:
                    self._activity_cache.pop(track.id, None)
                    continue
                previous = self._last_poses.get(track.id)
                result = classify_pose(pose, previous)
                self._last_poses[track.id] = pose
                self._activity_cache[track.id] = Activity(
                    track_id=track.id,
                    label=result.label,
                    box=track.box,
                    confidence=result.confidence,
                    position=position_word(pan_of(track.box, frame.width)),
                    reason=result.reason,
                )
        current_ids = {track.id for track in people}
        for track_id in list(self._activity_cache):
            if track_id not in current_ids:
                self._activity_cache.pop(track_id, None)
                self._last_poses.pop(track_id, None)
        return [
            self._activity_cache[track.id]
            for track in people
            if track.id in self._activity_cache
        ]

    async def _perception_loop(self) -> None:
        while True:
            await self._navigation_tick()
            if self._describe_active or self._warming:
                # The detector, speech models and VLM all want the same cores.
                # Freeze the camera loop while a description runs or while
                # startup loads the voice, so the greeting is not delayed.
                await asyncio.sleep(0.1)
                continue
            if self.detector.error:
                # Without weights every frame would raise and print a traceback
                # at camera rate. The status panel already explains the cause.
                await asyncio.sleep(1.0)
                continue
            frame = self.source.latest()
            if (
                frame is not None
                and frame.image is not None
                and frame is not self.last_frame
            ):
                try:
                    scene, events = await asyncio.to_thread(self._analyze, frame)
                except Exception:
                    traceback.print_exc()
                else:
                    self.last_frame = frame
                    self.scene = scene
                    self.memory.observe(scene.items, now=scene.timestamp)
                    try:
                        await self._handle_events(events)
                        await self._handle_motion_alerts(scene.motions)
                        await self._handle_fall_alerts(scene.activities)
                    except Exception:  # pragma: no cover - audio/page failure
                        traceback.print_exc()
                    self._notify()
            await asyncio.sleep(self.PERCEPTION_INTERVAL)

    async def _navigation_tick(self) -> None:
        """Advance the demo walker and speak one cue at a time.

        The laptop has no GPS or compass, so ``nav_simulate_walk`` moves the
        route from elapsed time. On a phone a position source calls
        ``navigation.advance`` instead. Speech is fire-and-forget so a cue does
        not freeze the camera loop; the next tick is suppressed while talking.
        """
        now = time.monotonic()
        elapsed = max(0.0, now - self._nav_last_tick)
        self._nav_last_tick = now
        if not self.navigation.guiding or not self.settings.nav_simulate_walk:
            return
        if self.listening or self._processing or self.speaking or elapsed <= 0:
            return
        reply = self.navigation.tick(min(elapsed, 1.0))
        if reply is None:
            return
        self.answer = reply.text
        self.status = self.navigation.status_line()
        self._notify()
        print(f"[nav] {reply.text!r}", flush=True)
        asyncio.create_task(self._say(reply.text))

    def set_altitude(
        self,
        altitude_m: float | None,
        accuracy_m: float | None = None,
    ) -> FloorState:
        """Feed a barometer/GPS altitude; returns the estimated floor band.

        The UI owns the platform barometer (``ft.Barometer``) because services
        need a ``Page``. This method is the seam; it never raises.
        """
        state = self.navigation.set_altitude(altitude_m, accuracy_m)
        self.last_floor = state
        return state

    def set_pressure(self, pressure_hpa: float) -> FloorState:
        """Barometer entry point: hPa from ``ft.Barometer`` -> floor state."""
        return self.set_altitude(pressure_to_altitude(pressure_hpa))

    def calibrate_ground(self, altitude_m: float) -> FloorState:
        """Call at street level so floor estimates are relative to the ground."""
        state = self.navigation.calibrate_ground(altitude_m)
        self.last_floor = state
        return state

    def floor_advice(self) -> str:
        return self.navigation.floor_advice()

    def set_heading(
        self,
        heading_deg: float,
        accuracy_deg: float | None = None,
    ) -> HeadingReading:
        reading = self.heading_filter.add(heading_deg, accuracy_deg)
        self.last_heading = reading
        self.navigation.set_heading(reading.heading_deg)
        return reading

    def add_magnetometer(
        self,
        mx: float,
        my: float,
        mz: float,
        ax: float,
        ay: float,
        az: float,
    ) -> HeadingReading:
        """Raw mag + accel -> filtered true heading, with HK declination."""
        heading = heading_from_magnetometer(
            mx,
            my,
            mz,
            ax,
            ay,
            az,
            declination_deg=self.settings.nav_declination_deg,
            offset_deg=self.settings.nav_heading_offset_deg,
        )
        return self.set_heading(heading)

    def clear_heading(self) -> None:
        self.heading_filter.reset()
        self.last_heading = None
        self.navigation.set_heading(None)

    def add_motion_sample(
        self,
        ax: float,
        ay: float,
        az: float,
        gx: float = 0.0,
        gy: float = 0.0,
        gz: float = 0.0,
        altitude_m: float | None = None,
        timestamp: float | None = None,
    ) -> MotionPrediction | None:
        """Feed one IMU/barometer sample; returns a prediction at the hop rate."""
        prediction = self.motion.add(
            MotionSample(
                ax=ax,
                ay=ay,
                az=az,
                gx=gx,
                gy=gy,
                gz=gz,
                altitude_m=altitude_m,
                timestamp=time.monotonic() if timestamp is None else timestamp,
            )
        )
        if prediction is not None:
            self.last_motion = prediction
            self.last_floor = self.navigation.set_motion(prediction.motion)
        return prediction

    def process_motion_samples(
        self, samples: list[tuple[float, ...]]
    ) -> tuple[MotionPrediction | None, int]:
        """Batch entry point for a background sensor loop.

        Each tuple is ``(ax, ay, az, gx, gy, gz, altitude_m, timestamp)``.
        Keeping the original timestamps preserves the window duration and the
        barometric slope; using the batch-arrival time would collapse them.
        Returns the last motion prediction and the number of steps detected.
        """
        prediction = None
        steps = 0
        for sample in samples:
            if len(sample) < 8:
                continue
            prediction = self.add_motion_sample(
                ax=sample[0],
                ay=sample[1],
                az=sample[2],
                gx=sample[3],
                gy=sample[4],
                gz=sample[5],
                altitude_m=sample[6],
                timestamp=sample[7],
            )
            if self.steps.add(
                sample[0], sample[1], sample[2], sample[7]
            ):
                steps += 1
        return prediction, steps

    def add_motion_samples(
        self, samples: list[tuple[float, ...]]
    ) -> MotionPrediction | None:
        return self.process_motion_samples(samples)[0]

    def advance_steps(self, steps: int) -> NavigationReply | None:
        """Advance the route from detected footfalls when GPS is unavailable."""
        if steps <= 0 or not self.navigation.guiding or self.settings.nav_simulate_walk:
            return None
        reply = self.navigation.advance(steps * self.settings.nav_step_length_m)
        if reply is None:
            return None
        self.answer = reply.text
        self.status = self.navigation.status_line()
        self._notify()
        print(f"[nav] steps {steps} -> {reply.text!r}", flush=True)
        if not self.speaking:
            asyncio.create_task(self._say(reply.text))
        return reply

    def set_motion(self, motion: VerticalMotion) -> None:
        self.last_motion = MotionPrediction(motion, 1.0, "external")
        self.last_floor = self.navigation.set_motion(motion)

    def motion_advice(self) -> str:
        return self.navigation.motion_advice()

    async def read_floor_sign(self) -> str:
        """Read a floor number from the current frame and correct the estimate."""
        frame = self.last_frame
        if frame is None or frame.image is None:
            return "I don't have a picture right now."
        if not self.text_reader.available():
            return "Floor-sign reading is not installed."
        lines = await asyncio.to_thread(self.text_reader.read, frame.image)
        reading = floor_from_lines(lines)
        if reading is None or reading.confidence < 0.4:
            return "I can't read a floor number."
        state = self.navigation.set_floor_override(
            reading.floor, reading.confidence
        )
        self.last_floor = state
        floor_text = "ground floor" if reading.floor == 0 else f"floor {reading.floor}"
        advice = self.navigation.floor_advice()
        reply = f"I read {floor_text}."
        if advice:
            reply = f"{reply} {advice}"
        self.status = f"floor: {floor_text}"
        self._notify()
        return reply

    # ------------------------------------------------------------------ alerts

    async def _handle_events(self, events: list[AlertEvent]) -> None:
        style = self._alert_style()
        if not self.settings.alerts_enabled or style is AlertStyle.OFF:
            if self._alerting:
                await self.speaker.silence_alerts()
                self._alerting = False
            return

        if not self.scene.hazards:
            if self._alerting:
                await self.speaker.silence_alerts()
                self._alerting = False
            return

        # FAR is the "tracked but not worth a sound" band. A change *to* FAR
        # means the object moved away; it must not play a farewell chime (and
        # must not vibrate) while another hazard keeps the loop running.
        interesting = [
            event
            for event in events
            if event.kind != "clear" and event.hazard.band is not Band.FAR
        ]
        if not interesting:
            return

        hazard = max(
            (event.hazard for event in interesting),
            key=lambda item: _severity(item.band),
        )
        close = hazard.band is Band.CLOSE
        escalation = any(
            event.previous is None
            or _severity(event.hazard.band) > _severity(event.previous)
            for event in interesting
        )

        # Haptics are private and carry urgency without noise.
        if self.settings.haptics_enabled:
            await self.speaker.haptic("heavy" if close else "light")

        if style is AlertStyle.HAPTIC:
            self._alerting = True
            return

        if style is AlertStyle.VOICE:
            # No beeps at all; one short word only when something is close.
            if close and escalation:
                await self._say("Careful.")
            self._alerting = True
            return

        wav = self.earcons.pattern(hazard.band, hazard.vertical, style)
        if wav is None:
            return
        await self.speaker.earcon(
            wav,
            volume=self.settings.alert_volume,
            balance=hazard.pan,
            loop=True,
        )
        self._alerting = True

    async def _handle_motion_alerts(self, motions: list[Motion]) -> None:
        """One deterministic cue for an approaching vehicle in the corridor."""
        if not self.settings.alerts_enabled:
            return
        if not self.settings.vehicle_alerts_enabled:
            return
        style = self._alert_style()
        if style is AlertStyle.OFF:
            return
        now = time.monotonic()
        if now - self._last_motion_alert_at < self.VEHICLE_ALERT_GLOBAL_COOLDOWN:
            return
        candidates: list[Motion] = []
        for motion in motions:
            if motion.label not in self.VEHICLE_LABELS:
                continue
            if not motion.moving or not motion.approaching:
                continue
            if motion.distance_m is None:
                continue
            if motion.distance_m > self.VEHICLE_ALERT_M:
                continue
            # The hazard layer already chimes inside the close band.
            if motion.distance_m <= self.settings.alert_close_m:
                continue
            if abs(motion.pan) > self.settings.corridor + 0.10:
                continue
            if motion.confidence < 0.30:
                continue
            if now - self._motion_alerted.get(motion.track_id, 0.0) < (
                self.VEHICLE_ALERT_COOLDOWN
            ):
                continue
            candidates.append(motion)
        for track_id in list(self._motion_alerted):
            if now - self._motion_alerted[track_id] > 10.0:
                del self._motion_alerted[track_id]
        if not candidates:
            return
        motion = min(candidates, key=lambda item: item.distance_m or 1e9)
        self._motion_alerted[motion.track_id] = now
        self._last_motion_alert_at = now
        if self.settings.haptics_enabled:
            await self.speaker.haptic("medium")
        if style is AlertStyle.HAPTIC:
            return
        label = speakable(motion.label)
        if style is AlertStyle.VOICE:
            await self._say(f"{label.capitalize()} approaching.")
            return
        await self.speaker.earcon(
            self.earcons.vehicle(),
            volume=self.settings.alert_volume,
            balance=max(-1.0, min(1.0, motion.pan)),
            loop=False,
        )

    async def _handle_fall_alerts(self, activities: list[Activity]) -> None:
        """Announce a persistent fallen pose once, with a cooldown."""
        if not self.settings.alerts_enabled:
            self._fall_since.clear()
            return
        if not self.settings.fall_alerts_enabled:
            self._fall_since.clear()
            return
        now = time.monotonic()
        current: set[int] = set()
        for activity in activities:
            if activity.label != "fallen":
                continue
            if activity.confidence < self.FALL_CONFIDENCE:
                continue
            current.add(activity.track_id)
            since = self._fall_since.setdefault(activity.track_id, now)
            if now - since < self.FALL_PERSIST_SECONDS:
                continue
            if now - self._fall_alerted.get(activity.track_id, 0.0) < (
                self.FALL_COOLDOWN
            ):
                continue
            self._fall_alerted[activity.track_id] = now
            self._last_fall_alert_at = now
            style = self._alert_style()
            if self.settings.haptics_enabled:
                await self.speaker.haptic("heavy")
            if style is AlertStyle.OFF or style is AlertStyle.HAPTIC:
                return
            if style is AlertStyle.VOICE:
                await self._say("A person may have fallen.")
                return
            await self.speaker.earcon(
                self.earcons.fall(),
                volume=self.settings.alert_volume,
                loop=False,
            )
            return
        for track_id in list(self._fall_since):
            if track_id not in current:
                del self._fall_since[track_id]
        for track_id in list(self._fall_alerted):
            if track_id not in current and now - self._fall_alerted[track_id] > 120.0:
                del self._fall_alerted[track_id]

    def _alert_style(self) -> AlertStyle:
        try:
            return AlertStyle(self.settings.alert_style)
        except ValueError:
            return AlertStyle.SOFT

    def _silence_soon(self) -> None:
        """Stop a looping chime after a settings change (sync caller)."""
        self._alerting = False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        loop.create_task(self.speaker.silence_alerts())

    async def _record_with_duck(
        self,
        max_seconds: float,
        stop_event: threading.Event,
        endpoint: LiveEndpoint | None,
        idle_timeout: float | None = None,
        duck_immediately: bool = False,
    ) -> np.ndarray:
        """Record, lowering the alert chime while the user is speaking.

        The chime is generated locally and plays from the same speaker as the
        user's voice; leaving it at full level while the ASR listens measurably
        destroys the wake phrase (tested: 0.45 volume removed "hey vision" from
        the transcript). Ducking keeps a safety cue audible without masking
        speech. Push-to-talk sets ``duck_immediately`` because the press is an
        explicit "I am about to speak" signal; the wake loop ducks on VAD.
        """
        task = asyncio.ensure_future(
            self.microphone.record(
                max_seconds,
                stop_event,
                endpoint,
                idle_timeout,
            )
        )
        ducked = False
        try:
            if duck_immediately:
                await self.speaker.duck_alerts(True)
                ducked = True
            while not task.done():
                if endpoint is not None and endpoint.started and not ducked:
                    await self.speaker.duck_alerts(True)
                    ducked = True
                await asyncio.sleep(0.05)
            return task.result()
        finally:
            # A cancelled assistant (window closed, backend switch) must not
            # leave the recorder task running with the microphone open.
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    traceback.print_exc()
            elif not task.cancelled():
                task.exception()
            if ducked:
                await self.speaker.duck_alerts(False)

    # -------------------------------------------------------------------- wake

    def pause_wake(self) -> None:
        """Stop accepting wake/hands-free utterances (Settings is open)."""
        self._wake_paused.set()
        self._wake_stop.set()

    def resume_wake(self) -> None:
        self._wake_paused.clear()

    async def _wake_loop(self) -> None:
        """Always-on VAD, one ASR pass per utterance, wake phrase required.

        Only Silero runs while the room is quiet. When speech appears, Parakeet
        transcribes the utterance and :meth:`handle_wake_text` decides whether
        it starts with the wake phrase. The microphone is paused whenever the
        assistant speaks or an explicit Talk session is recording.
        """
        while True:
            if not self.settings.wake_enabled or not self.microphone.available():
                await asyncio.sleep(0.5)
                continue
            if self._wake_paused.is_set():
                await asyncio.sleep(0.2)
                continue
            if (
                self.listening
                or self.speaking
                or self._warming
                or self._processing
                or time.monotonic() < self._speech_cooldown_until
            ):
                await asyncio.sleep(0.2)
                continue

            try:
                # Keep the wake capture open for a long silent stretch. A short
                # 2 s idle timeout used to stop/reopen the recorder every couple
                # of seconds, and a phrase spoken during the reopen gap was
                # lost. VAD still ends an utterance ~0.6 s after speech.
                endpoint = LiveEndpoint(
                    max_seconds=self.WAKE_MAX_SECONDS,
                    silence=self.WAKE_SILENCE_SECONDS,
                    min_speech=0.15,
                    threshold=self.settings.vad_threshold,
                )
            except Exception as exc:
                notice = f"VAD unavailable: {exc}"
                if notice != self._wake_notice:
                    self._wake_notice = notice
                    print(f"[wake] {notice}", flush=True)
                    self.status = notice
                    self._notify()
                await asyncio.sleep(2.0)
                continue

            self._wake_stop.clear()
            if self.listening or self.speaking or self._processing:
                # A Talk press or a typed question may have started between
                # the condition above and this clear.
                await asyncio.sleep(0.1)
                continue
            try:
                samples = await self._record_with_duck(
                    self.WAKE_MAX_SECONDS,
                    self._wake_stop,
                    endpoint,
                    None,
                )
            except MicrophoneError as exc:
                notice = f"microphone unavailable: {exc}"
                if notice != self._wake_notice:
                    self._wake_notice = notice
                    print(f"[wake] {notice}", flush=True)
                    self.status = notice
                    self._notify()
                await asyncio.sleep(2.0)
                continue
            except Exception:  # pragma: no cover - device specific
                traceback.print_exc()
                await asyncio.sleep(2.0)
                continue

            if self._wake_stop.is_set() or self.listening:
                await asyncio.sleep(0.1)
                continue

            speech = endpoint.speech()
            if speech is None:
                level = (
                    float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
                )
                if level > 0.01:
                    notice = f"no VAD speech (rms {level:.3f})"
                    if notice != self._wake_notice:
                        self._wake_notice = notice
                        print(f"[wake] {notice}", flush=True)
                continue
            self._wake_notice = None
            level_db = rms_db(speech)
            noise_db = noise_floor_db(samples)
            near, distance = self._voice_near(level_db, noise_db)
            self.last_voice_db = level_db
            self.last_noise_db = noise_db
            self.last_voice_distance_m = distance
            self.last_voice_near = near
            try:
                speech = normalize_peak(speech)
                text = await asyncio.to_thread(self.asr.transcribe, speech)
            except Exception:
                traceback.print_exc()
                continue
            peak = float(np.max(np.abs(speech))) if speech.size else 0.0
            print(
                f"[wake] heard {text!r} "
                f"({speech.size / 16000:.2f}s, peak {peak:.2f}, "
                f"voice {level_db:.0f} dB, room {noise_db:.0f} dB, "
                f"{'nearby' if near else 'too far/quiet'}"
                + (f", ~{distance:.1f} m" if distance is not None else "")
                + ")",
                flush=True,
            )
            self.heard = text.strip()
            try:
                reply = await self.handle_wake_text(
                    text,
                    voice_level_db=level_db,
                    noise_level_db=noise_db,
                )
            except Exception:  # pragma: no cover - audio/page failure
                traceback.print_exc()
                await asyncio.sleep(0.5)
                continue
            if reply is not None:
                self.last_user_db = level_db
            else:
                reason = (
                    "voice farther/quieter than the gate"
                    if not near
                    else "not a command or wake phrase"
                )
                print(f"[wake] ignored: {reason}", flush=True)

    def _navigation_accepts(self, text: str) -> bool:
        """Whether a bare utterance belongs to the active route dialogue.

        The confirmation prompt says "say yes", so "yes"/"no"/a choice must
        work without the wake phrase. While guiding, only the session's own
        controls are accepted; STOP/MUTE/HELP still stay behind the wake
        phrase, so a television saying "stop" cannot cancel a route.
        """
        if not (self.navigation.awaiting or self.navigation.guiding):
            return False
        request = parse(text)
        if request.intent in {Intent.STOP, Intent.MUTE, Intent.HELP}:
            return False
        spoken = normalize(text)
        if not spoken or len(spoken.split()) > self.HANDS_FREE_MAX_WORDS:
            return False
        if self.navigation.awaiting:
            # Destination, yes/no, or "the one on Wellington Street".
            return True
        return any(
            phrase in spoken
            for phrase in (
                "repeat",
                "again",
                "say that",
                "how far",
                "how much further",
                "distance left",
                "where am i",
                "where are we",
            )
        )

    async def handle_wake_text(
        self,
        text: str,
        voice_level_db: float | None = None,
        noise_level_db: float | None = None,
    ) -> str | None:
        """Handle one utterance; returns the reply, ``""`` for "Yes?", or None.

        None means "ignore it": background conversation that is neither a wake
        phrase nor a recognised command. With ``hands_free`` enabled, a command
        such as "what is in front of me" is answered without the wake phrase;
        unknown background speech is still ignored. After a wake-only utterance
        ("Hi David") the next utterance is accepted without the wake phrase for
        a few seconds.

        When the wake loop supplies ``voice_level_db``/``noise_level_db``, a
        bare command (no wake phrase) must also pass the proximity gate, so a
        passer-by several metres away is not answered.
        """
        now = time.monotonic()
        wake_word = self.settings.wake_word
        if self._is_own_voice(text):
            return None
        text = self._repair(text)
        self.heard = text
        near = True
        if (
            self.settings.voice_gate_enabled
            and voice_level_db is not None
            and noise_level_db is not None
        ):
            near, _distance = self._voice_near(voice_level_db, noise_level_db)
        command = strip_wake_word(text, wake_word)
        if command is None:
            if not near:
                return None
            if self.settings.hands_free and hands_free_intent(text):
                if len(normalize(text).split()) > self.HANDS_FREE_MAX_WORDS:
                    print(
                        "[wake] ignored: hands-free phrase too long "
                        f"({len(normalize(text).split())} words)",
                        flush=True,
                    )
                    return None
                # A television or a nearby conversation can repeat the same
                # sentence; do not answer an identical transcript twice in a
                # row.
                if (
                    normalize(text) == self._last_hands_free_text
                    and now - self._last_hands_free_at < 2.5
                ):
                    return None
                self._last_hands_free_text = normalize(text)
                self._last_hands_free_at = now
                if voice_level_db is not None:
                    self._calibrate_voice(voice_level_db)
                await self.speaker.earcon(
                    self.earcons.ping(), volume=self.settings.alert_volume
                )
                return await self.ask(text, repair=False)
            # A route confirmation/choice is a direct answer to a prompt. It
            # parses as UNKNOWN ("yes", "the first one", "repeat"), so the
            # normal follow-up filter would throw it away.
            if self._navigation_accepts(text):
                if voice_level_db is not None:
                    self._calibrate_voice(voice_level_db)
                self._await_command_until = 0.0
                return await self.ask(text, repair=False)
            if now >= self._await_command_until:
                return None
            # Follow-up window: accept a recognised command without the wake
            # word, but ignore background chatter instead of answering it.
            if parse(text).intent is Intent.UNKNOWN:
                return None
            if voice_level_db is not None:
                self._calibrate_voice(voice_level_db)
            self._await_command_until = 0.0
            return await self.ask(text, repair=False)

        if not command:
            self._await_command_until = now + 8.0
            self.status = f"listening… ({wake_word})"
            self._notify()
            await self.speaker.earcon(
                self.earcons.wake(), volume=self.settings.alert_volume
            )
            if voice_level_db is not None:
                self._calibrate_voice(voice_level_db)
            return ""

        if voice_level_db is not None:
            self._calibrate_voice(voice_level_db)
        return await self.ask(command, repair=False)

    def _voice_near(
        self, level_db: float, noise_db: float
    ) -> tuple[bool, float | None]:
        """Apply the hands-free proximity gate to measured levels.

        Before the first calibration there is no voice-specific reference, so
        only the room-noise test runs. A first command that is clearly above
        the room is accepted and becomes the calibration sample; a generic
        -28 dB reference would otherwise reject quiet microphones.
        """
        if not self.settings.voice_gate_enabled:
            return True, None
        if not self.settings.voice_calibrated:
            snr_ok = (
                float(level_db) - float(noise_db)
                >= float(self.settings.voice_gate_snr_db)
            )
            return snr_ok, None
        return voice_is_near(
            level_db,
            noise_db,
            reference_db=self.settings.voice_reference_db,
            reference_distance_m=self.settings.voice_reference_distance_m,
            max_distance_m=self.settings.voice_max_distance_m,
            min_snr_db=self.settings.voice_gate_snr_db,
        )

    def _calibrate_voice(self, level_db: float) -> None:
        """Learn the user's normal level from the first explicit interaction.

        A Talk press, a wake phrase, or a hands-free command that passed the
        gate is an intentional request, unlike ignored background chatter. One
        sample is enough to move the reference from the generic default to this
        user's microphone/voice; the Settings button can redo it later.
        """
        if self.settings.voice_calibrated:
            return
        self.settings.voice_reference_db = max(-70.0, min(-5.0, float(level_db)))
        self.settings.voice_calibrated = True
        self.apply_settings(self.settings)
        print(
            f"[voice] reference calibrated to {self.settings.voice_reference_db:.0f} dB",
            flush=True,
        )

    def _is_own_voice(self, text: str) -> bool:
        """Ignore the tail of the answer the microphone may still hear.

        ``FletSpeaker.speak`` now waits for the client to report completion, but
        a Bluetooth speaker or a slow client can still leak the last syllable
        into the next recording. Matching the transcript against the last answer
        is a cheap second line of defence against the "Stopped." loop.
        """
        if time.monotonic() - self._last_spoken_at > 6.0:
            return False
        heard = normalize(text)
        spoken = self._last_spoken
        if not heard or not spoken:
            return False
        if heard == spoken:
            return True
        # A long fragment made only of words from the last answer is its tail;
        # short words ("stop", "ahead") are plausible user commands and must
        # not be swallowed.
        words = heard.split()
        return len(words) >= 3 and set(words) <= set(spoken.split())

    # ------------------------------------------------------------------- listen

    async def listen(self) -> str:
        """Record, trim with VAD, transcribe, then answer.

        The UI calls this from the Talk button; a second call while recording
        stops it. Recording and recognition both run in worker threads so the
        camera preview keeps running.
        """
        if self.listening:
            self.stop_listening()
            return ""

        if self._processing and not self.speaking:
            # The previous utterance is still being recognised or answered.
            # Starting a second recorder would have two ASR/answer paths racing.
            # A Talk press while speech is *playing* is allowed: it is barge-in.
            return ""

        if not self.microphone.available():
            reply = (
                "The microphone is not available here. "
                "Use the text box or the quick buttons."
            )
            self.answer = reply
            self._notify()
            await self._say(reply)
            return reply

        # Pressing Talk is a barge-in: stop the current answer/chime so the
        # microphone does not record the assistant's own voice.
        await self.speaker.stop()

        endpoint = None
        try:
            endpoint = LiveEndpoint(
                max_seconds=self.settings.listen_seconds + 2,
                threshold=self.settings.vad_threshold,
            )
        except Exception:
            endpoint = None  # fall back to tap-to-stop plus a VAD pass

        self._wake_stop.set()
        self._await_command_until = 0.0
        self.listening = True
        self.heard = ""
        self.status = (
            "listening… speak, then pause" if endpoint else "listening… tap Talk to stop"
        )
        self._record_stop.clear()
        self._notify()
        await self.speaker.earcon(self.earcons.ping(), volume=self.settings.alert_volume)
        # Let the acknowledgement tone leave the speaker before opening the
        # microphone; otherwise the ASR can transcribe it as a word.
        await asyncio.sleep(0.2)

        samples = np.zeros(0, dtype=np.float32)
        microphone_error: str | None = None
        try:
            samples = await self._record_with_duck(
                self.settings.listen_seconds,
                self._record_stop,
                endpoint,
                duck_immediately=True,
            )
        except MicrophoneError as exc:
            microphone_error = str(exc)
        finally:
            self.listening = False
            self._wake_stop.clear()

        if microphone_error:
            reply = f"Recording failed: {microphone_error}"
            self.answer = reply
            self.status = "ready"
            self._notify()
            await self._say(reply)
            return reply

        self.status = "recognising…"
        self._notify()
        # Keep the wake loop from opening the microphone during ASR/VLM work.
        self._processing = True

        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0

        try:
            trimmed = endpoint.speech() if endpoint is not None else None
        except Exception:
            traceback.print_exc()
            trimmed = None
        if trimmed is None:
            try:
                trimmed = await asyncio.to_thread(
                    self.segmenter.trim,
                    samples,
                    self.settings.vad_threshold,
                )
            except Exception:
                traceback.print_exc()
                trimmed = samples  # fall back to the raw recording

        if (
            (trimmed is None or trimmed.size < int(16000 * 0.2))
            and rms > 0.01
        ):
            # An explicit Talk press means the user intended speech. If Silero
            # missed a soft onset, retry once with a more sensitive threshold
            # before telling them nothing was heard.
            try:
                retry = await asyncio.to_thread(
                    self.segmenter.trim,
                    samples,
                    max(0.15, self.settings.vad_threshold - 0.10),
                )
            except Exception:
                traceback.print_exc()
                retry = None
            if retry is not None and retry.size >= int(16000 * 0.2):
                print("[asr] retried VAD at a lower threshold", flush=True)
                trimmed = retry

        print(
            f"[asr] recorded {samples.size / 16000:.2f}s "
            f"(rms {rms:.3f}, peak {peak:.2f}), "
            f"speech {0 if trimmed is None else trimmed.size / 16000:.2f}s",
            flush=True,
        )

        if trimmed is None or trimmed.size < int(16000 * 0.2):
            reply = (
                "I didn't hear anything. Check the microphone in Settings."
                if rms < 0.005
                else "I didn't hear any speech. Please try again."
            )
            self.answer = reply
            self.status = "ready"
            # Keep the microphone available for a repeat even if the user does
            # not press Talk again (the wake loop picks it up).
            self._await_command_until = time.monotonic() + self.settings.follow_up_seconds
            self._notify()
            await self._say(reply)
            self._processing = False
            return reply

        self.last_voice_db = rms_db(trimmed)
        self.last_noise_db = noise_floor_db(samples)
        self.last_user_db = self.last_voice_db
        self._calibrate_voice(self.last_voice_db)
        near, distance = self._voice_near(self.last_voice_db, self.last_noise_db)
        self.last_voice_distance_m = distance
        # An explicit Talk press is always answered; the gate is for hands-free.
        self.last_voice_near = True
        print(
            f"[asr] voice {self.last_voice_db:.0f} dB, "
            f"room {self.last_noise_db:.0f} dB, "
            f"{'nearby' if near else 'would be gated'}"
            + (f", ~{distance:.1f} m" if distance is not None else ""),
            flush=True,
        )
        trimmed = normalize_peak(trimmed)
        started = time.perf_counter()
        try:
            text = await asyncio.to_thread(self.asr.transcribe, trimmed)
        except AsrError as exc:
            reply = f"Speech recognition is unavailable: {exc}"
            self.answer = reply
            self.status = "ready"
            self._notify()
            await self._say(reply)
            self._processing = False
            return reply
        except Exception:
            traceback.print_exc()
            text = ""

        self.heard = self._repair(text.strip())
        print(
            f"[asr] {self.asr.name} {time.perf_counter() - started:.2f}s "
            f"-> {self.heard!r}",
            flush=True,
        )
        if not self.heard:
            reply = "I didn't catch that. Please say it again."
            self.answer = reply
            self.status = "ready"
            self._await_command_until = time.monotonic() + self.settings.follow_up_seconds
            self._notify()
            await self._say(reply)
            self._processing = False
            return reply

        self.status = f"heard: {self.heard}"
        # A previous answer interrupted by speaker.stop() may still be
        # unwinding; give it a moment so barge-in is not rejected as busy.
        for _ in range(20):
            if not self._answering:
                break
            await asyncio.sleep(0.05)
        try:
            return await self.ask(self.heard, repair=False)
        finally:
            self._processing = False

    def stop_listening(self) -> None:
        self._record_stop.set()
        if self.listening:
            self.listening = False
            self.status = "ready"
            self._notify()

    # -------------------------------------------------------------------- talk

    def _repair(self, text: str) -> str:
        """Correct transit words before intent parsing (see domain.asr_repair)."""
        result = repair_transcript(text, enabled=self.settings.asr_repair)
        self.last_repairs = [
            (correction.heard, correction.fixed)
            for correction in result.corrections
        ]
        if result.changed:
            print(f"[asr] repaired {result.summary()}", flush=True)
        return result.text

    def _target_for(self, request: Request) -> str | None:
        """Explicit target, else the referent of "it"/"there"/person from memory."""
        if request.target:
            return request.target
        if request.reference:
            referent = self.memory.resolve(request.reference)
            if referent is not None:
                return referent.label
        return None

    @staticmethod
    def _person_pronoun_in(text: str) -> str | None:
        for word in normalize(text or "").split():
            if word in {"he", "him", "she", "her", "they", "them"}:
                return word
        return None

    def _referent_for(self, request: Request, text: str = "") -> Referent | None:
        if request.reference:
            referent = self.memory.resolve(request.reference)
            if referent is not None:
                return referent
        pronoun = self._person_pronoun_in(text)
        if pronoun:
            return self.memory.resolve(pronoun)
        return None

    @staticmethod
    def _box_iou(first: Box, second: Box) -> float:
        x1 = max(first.x1, second.x1)
        y1 = max(first.y1, second.y1)
        x2 = min(first.x2, second.x2)
        y2 = min(first.y2, second.y2)
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0:
            return 0.0
        union = first.width * first.height + second.width * second.height - inter
        return inter / union if union > 0 else 0.0

    def _detection_for_referent(
        self, referent: Referent | None, target: str | None = None
    ) -> Detection | None:
        """Pick the detection matching a remembered referent (box first)."""
        if referent is None or not self.scene.detections:
            return None
        wanted = canonical_object(referent.label or target or "")
        candidates = [
            detection
            for detection in self.scene.detections
            if wanted
            and (
                canonical_object(detection.label) == wanted
                or canonical_object(speakable(detection.label)) == wanted
            )
        ]
        if not candidates and referent.kind == "person":
            candidates = [
                detection
                for detection in self.scene.detections
                if detection.label == "person"
            ]
        if not candidates:
            return None
        if referent.box is not None:
            best = max(
                candidates,
                key=lambda detection: self._box_iou(detection.box, referent.box),
            )
            if self._box_iou(best.box, referent.box) >= 0.2:
                return best
        return self._focus_detection(candidates)

    def _remember_person(self, detection: Detection, answer: str) -> None:
        frame = self.last_frame
        position = (
            position_word(pan_of(detection.box, frame.width))
            if frame is not None
            else "ahead"
        )
        distance = (
            self._distance_of(detection, frame)
            if frame is not None
            else None
        )
        self.memory.remember(
            Referent(
                kind="person",
                label="person",
                box=detection.box,
                position=position,
                distance_m=distance,
                detail=answer,
            )
        )

    def _remember_reason_result(
        self,
        text: str,
        answer: str,
        detection: Detection | None,
        referent: Referent | None,
    ) -> None:
        if not answer:
            return
        if detection is not None:
            if detection.label == "person":
                self._remember_person(detection, answer)
                return
            frame = self.last_frame
            position = (
                position_word(pan_of(detection.box, frame.width))
                if frame is not None
                else "ahead"
            )
            self.memory.remember(
                Referent(
                    kind="object",
                    label=speakable(detection.label),
                    box=detection.box,
                    position=position,
                    detail=answer,
                )
            )
            return
        lowered = normalize(text)
        answer_lower = (answer or "").lower()
        person_words = {
            "who",
            "he",
            "him",
            "she",
            "her",
            "they",
            "them",
            "person",
            "man",
            "woman",
            "child",
            "boy",
            "girl",
            "guy",
            "lady",
        }
        mentions_person = bool(set(lowered.split()) & person_words) or any(
            word in answer_lower
            for word in (
                "man",
                "woman",
                "person",
                "boy",
                "girl",
                "child",
                "individual",
                "student",
                "lady",
                "guy",
                "people",
            )
        )
        if referent is not None and referent.kind == "person" and mentions_person:
            self.memory.remember(
                Referent(
                    kind="person",
                    label="person",
                    box=referent.box,
                    position=referent.position,
                    detail=answer,
                )
            )
            return
        if not mentions_person:
            return
        people = [
            detection
            for detection in self.scene.detections
            if detection.label == "person"
        ]
        person = self._focus_detection(people) if people else None
        if person is not None:
            self._remember_person(person, answer)
        elif "who" in lowered.split():
            self.memory.remember(
                Referent(kind="person", label="person", detail=answer)
            )

    @staticmethod
    def _detection_for_scene_item(
        item, detections: list[Detection]
    ) -> Detection | None:
        """Find the detection that produced a SceneItem (prefer exact box)."""
        candidates = [
            detection
            for detection in detections
            if speakable(detection.label) == item.label
        ]
        if not candidates:
            return None
        for detection in candidates:
            if detection.box == item.box:
                return detection
        return max(candidates, key=lambda detection: detection.score)

    async def _primary_scene_certain(
        self,
        items,
        detections: list[Detection],
        frame: Frame | None,
    ) -> bool:
        """Is the main (largest) scene item confident enough to state plainly?

        A single marginal extra box used to prefix the whole summary with
        "I am not sure." even when the main obstacle was high confidence. Only
        the primary item gates that blanket hedge; if its YOLO score is low,
        CLIP can confirm the crop instead of staying unsure.
        """
        if not items:
            return True
        detection = self._detection_for_scene_item(items[0], detections)
        if detection is None:
            return True
        if detection.score >= self.UNCERTAIN_SCORE:
            return True
        if frame is not None and self.clip.available():
            _verified, certain = await self._detection_check(
                detection.label, detection, frame
            )
            return certain
        return False

    async def _room_match(self):
        """Classify the current room with CLIP text prompts + references."""
        frame = self.last_frame
        if frame is None or frame.image is None or self.room_classifier is None:
            return None
        if type(self.room_classifier) is RoomClassifier:
            if (
                self._describe_active
                or not self.clip.available()
                or not hasattr(self.clip, "encode_image")
                or not hasattr(self.clip, "embed_prompt")
            ):
                return None
        if self._describe_active:
            return None
        self._describe_active = True
        try:
            match = await asyncio.to_thread(
                self.room_classifier.classify,
                frame.image,
                self.clip,
                self.gallery,
            )
        except Exception:
            traceback.print_exc()
            return None
        finally:
            self._describe_active = False
        if match is not None:
            print(
                f"[room] {match.kind} score {match.score:.2f} "
                f"margin {match.margin:.2f} ({match.source}) "
                f"confident={match.confident}",
                flush=True,
            )
        return match

    async def _handle_room_check(self, kind: str) -> str:
        asked_label = room_label(kind)
        match = await self._room_match()
        if match is None or not match.confident:
            return f"I can't tell for sure whether this is {asked_label}."
        if match.kind == kind:
            return f"Yes, this looks like {match.label}."
        return f"No, this looks like {match.label}, not {asked_label}."

    @staticmethod
    def _room_answer_conflicts(answer: str, room) -> bool:
        lowered = (answer or "").lower()
        for kind in ROOM_SPECS:
            if kind == room.kind:
                continue
            for word in room_conflict_words(kind):
                if re.search(rf"\b{re.escape(word)}\b", lowered):
                    return True
        return False

    def _scene_context(self, detections: list[Detection] | None = None) -> str:
        counts: dict[str, int] = {}
        pool = self.scene.detections if detections is None else detections
        for detection in pool:
            label = speakable(detection.label)
            counts[label] = counts.get(label, 0) + 1
        return ", ".join(
            f"{count} {label if count == 1 else self._plural(label)}"
            for label, count in sorted(counts.items())
        )

    def _supports_fine_scan(self) -> bool:
        return bool(
            callable(getattr(self.detector, "detect_tiled", None))
            and not getattr(self.detector, "error", None)
        )

    async def _fine_scan(self, target: str | None = None) -> list[Detection]:
        """Run a zoomed overlapping-tile YOLO pass on the current frame.

        Only on request (locate/count/describe/scene), never every perception
        tick: on CPU it is ~4-9 detector passes (~0.1 s here). This is what
        lets a small cup on a far table be found without walking up to it.
        """
        if not self._supports_fine_scan() or self._describe_active:
            return []
        frame = self.last_frame
        if frame is None or frame.image is None:
            return []
        detect_tiled = self.detector.detect_tiled
        confidence = max(
            self.FINE_SCAN_MIN_CONFIDENCE,
            min(0.60, self.settings.confidence * self.FINE_SCAN_CONFIDENCE_FACTOR),
        )
        self._describe_active = True
        try:
            detections = await asyncio.to_thread(
                detect_tiled, frame.image, confidence=confidence
            )
        except Exception:
            traceback.print_exc()
            return []
        finally:
            self._describe_active = False
        if not detections:
            return []
        labels = ", ".join(
            f"{detection.label} {detection.score:.2f}"
            for detection in detections[:5]
        )
        suffix = f" for {target!r}" if target else ""
        print(
            f"[zoom] {len(detections)} candidates{suffix}: {labels}",
            flush=True,
        )
        return detections

    def _match_in(
        self, detections: list[Detection], target: str
    ) -> Detection | None:
        """Best fuzzy label match in a list of detections (scene or zoomed)."""
        wanted = canonical_target(target)
        best: Detection | None = None
        best_score = 0.0
        for detection in detections:
            score = max(
                SequenceMatcher(None, detection.label, wanted).ratio(),
                SequenceMatcher(None, speakable(detection.label), wanted).ratio(),
            )
            if wanted in detection.label or detection.label in wanted:
                score = max(score, 0.9)
            if score > best_score:
                best_score, best = score, detection
        return best if best_score >= 0.6 else None

    def _with_memory_context(self, question: str) -> str:
        """Keep a VLM answer consistent with earlier detector counts."""
        if self.describer.name == "fake":
            return question
        count_ref = self.memory.last("count")
        if count_ref is None or not count_ref.detail:
            return question
        note = f" Previously counted: {count_ref.detail}"
        scene = self._scene_context()
        if scene:
            note += f" Detector context: {scene}."
        note += " Keep the answer consistent with these observations."
        return f"{question}{note}"

    def _log_scene(self, text: str) -> None:
        """One line showing exactly what the detector saw for this answer."""
        frame = self.last_frame
        width = frame.width if frame else 0
        height = frame.height if frame else 0
        detections = ", ".join(
            f"{item.label} {item.score:.2f}"
            f"@{int(item.box.x1)},{int(item.box.y1)},"
            f"{int(item.box.x2)},{int(item.box.y2)}"
            for item in self.scene.detections[:6]
        ) or "none"
        items = ", ".join(item.speech for item in self.scene.items[:3]) or "none"
        print(
            f"[scene] {text!r} {width}x{height} "
            f"detections=[{detections}] items=[{items}]",
            flush=True,
        )

    async def ask(self, text: str, repair: bool = True) -> str:
        """Answer one command, refusing a second non-control command.

        The wake loop and push-to-talk serialise through ``_processing``, but
        the typed box and quick buttons can fire twice. Two concurrent asks
        would race on ``answer``/``status`` and start two model passes. STOP
        stays an interrupt and is allowed through.
        """
        prepared = self._repair(text) if repair else text
        request = parse(prepared)
        if self._answering and request.intent is not Intent.STOP:
            reply = "I'm still answering the last question. Say stop to interrupt."
            self.status = "still answering…"
            self._notify()
            print(f"[answer] busy: {prepared!r}", flush=True)
            return reply
        self._answering = True
        try:
            return await self._ask_impl(prepared, repair=False)
        finally:
            self._answering = False

    async def _ask_impl(self, text: str, repair: bool = True) -> str:
        if repair:
            text = self._repair(text)
        request = parse(text)
        self.status = f"heard: {text.strip() or '(nothing)'}"
        self.heard = text.strip() or self.heard
        try:
            self._log_scene(text)
        except Exception:  # pragma: no cover - logging must never block an answer
            traceback.print_exc()
        # Pause the always-on microphone while we transcribe/answer; `speaking`
        # only covers synthesis, and a VLM answer can take several seconds.
        self._processing = True
        self._wake_stop.set()
        try:
            # A route dialogue owns the next "yes", "the first one", "repeat"
            # or "how far" answer. Control commands still go through the normal
            # parser so STOP/MUTE/HELP cannot be swallowed by navigation.
            # While a route dialogue is waiting for a destination/choice/yes,
            # only free text (UNKNOWN) belongs to navigation. A clear scene,
            # sign, locate or floor question must still be answered normally;
            # otherwise "what is in front of me" becomes "say yes to start".
            # While already guiding, the session's repeat/how-far/where-am-I
            # controls still run first.
            nav_owns_text = self.navigation.guiding or request.intent is Intent.UNKNOWN
            if (
                request.intent not in {Intent.STOP, Intent.MUTE, Intent.HELP}
                and nav_owns_text
            ):
                nav_reply = self.navigation.handle(text)
                if nav_reply is not None:
                    reply = nav_reply.text
                    self.answer = reply
                    self.status = self.navigation.status_line()
                    if nav_reply.kind == "route":
                        self._nav_last_tick = time.monotonic()
                    self._await_command_until = (
                        time.monotonic() + self.settings.follow_up_seconds
                    )
                    self.memory.note_turn(text, reply, "route")
                    self._notify()
                    print(f"[nav] {text!r} -> {reply!r}", flush=True)
                    await self._say(reply)
                    return reply

            if request.intent is Intent.FIND:
                target = self._target_for(request)
                if target:
                    self._cancel_search()
                    reply = f"Looking for the {target}."
                    self.answer = reply
                    self.status = f"searching: {target}"
                    self.memory.note_turn(text, reply, request.intent.value)
                    self._notify()
                    await self._say(reply)
                    self._search_task = asyncio.create_task(
                        self._run_search(target)
                    )
                    print(f"[answer] {text!r} -> {reply!r}", flush=True)
                    return reply

            reply = await self._respond(request, text)
            self.answer = reply
            self._await_command_until = (
                time.monotonic() + self.settings.follow_up_seconds
            )
            self.memory.note_turn(text, reply, request.intent.value)
            self._notify()
            print(f"[answer] {text!r} -> {reply!r}", flush=True)
            if request.intent is not Intent.STOP:
                await self._say(reply)
            return reply
        finally:
            self._processing = False

    # Bare deictic identification ("what is this?", "what is it?") points at
    # the current view, not at whatever the last conversation turn was about.
    BARE_IDENTIFY_QUESTIONS = frozenset(
        {
            "what is this",
            "what's this",
            "what is that",
            "what's that",
            "what is it",
            "what's it",
        }
    )

    async def _respond(self, request: Request, text: str = "") -> str:
        bare_identify = normalize(text) in self.BARE_IDENTIFY_QUESTIONS
        if request.target and request.intent in {
            Intent.CHECK,
            Intent.LOCATE,
            Intent.DESCRIBE,
            Intent.COUNT,
            Intent.FIND,
        }:
            # Keep the noun for a follow-up "How many?" even if the locate
            # attempt below finds nothing in the frame right now.
            self.memory.remember_query(request.target)
        referent = None if bare_identify else self._referent_for(request, text)
        if (
            request.intent in {Intent.DESCRIBE, Intent.LOCATE}
            and request.reference
            and not bare_identify
        ):
            referent = self.memory.resolve(request.reference)
            if referent is not None and referent.kind in {"sign", "place"} and referent.detail:
                lowered = referent.detail.strip().lower()
                if request.intent is Intent.LOCATE and lowered.startswith(
                    ("i can't see", "i don't see", "i couldn't", "no, ")
                ):
                    return "No, I didn't find one."
                if request.intent is Intent.LOCATE and not any(
                    word in lowered
                    for word in ("ahead", "left", "right", "toward", "metre")
                ):
                    where = {
                        "left": "on your left",
                        "right": "on your right",
                    }.get(referent.position, "ahead")
                    return f"The {referent.label} is {where}."
                return referent.detail
        if request.intent is Intent.CHECK and request.reference:
            referent = self.memory.resolve(request.reference)
            if referent is not None and referent.kind in {"sign", "place"}:
                detail = referent.detail.strip()
                lowered = detail.lower()
                if lowered.startswith(
                    ("i can't see", "i don't see", "i couldn't", "no, ")
                ):
                    return "No, I didn't find one."
                if detail.startswith(
                    ("Yes", "This is", "This looks", "I see", "Exit", "The ")
                ):
                    return detail
                return f"Yes, {referent.label}."
        if request.intent is Intent.SCENE:
            frame = self.last_frame
            detections = self.scene.detections
            items = self.scene.items
            fine = await self._fine_scan()
            if fine and frame is not None:
                detections = merge_detections(list(detections) + list(fine))
                items = scene_items(
                    detections,
                    frame.width,
                    frame.height,
                    camera=self.camera,
                    surface_height_m=self.settings.surface_height_m,
                    min_ratio=self.settings.min_size_ratio,
                )
            # If the detector sees nothing at all, a real VLM can still answer
            # "what do you see?" from the whole frame instead of reporting an
            # empty scene.
            if (
                not items
                and self.describer.name != "fake"
                and not self.describer.error
                and frame is not None
                and frame.image is not None
            ):
                return await self._describe(
                    None, text or "What do you see?", full_frame=True
                )
            reply = describe_items(items)
            if reply and not await self._primary_scene_certain(
                items, detections, frame
            ):
                reply = f"I am not sure. {reply}"
            # In a street/skyline scene the detector may only see people and
            # cars. Add a local HK reference match when the frame looks like
            # one of the bundled city views.
            if not items or all(
                item.label
                in {"person", "car", "bus", "truck", "bicycle", "motorcycle"}
                for item in items
            ):
                surface = await self._surface_context()
                if surface:
                    reply = f"{reply} {surface}"
                else:
                    city = await self._gallery_best(
                        kinds={"city", "landmark"}
                    )
                    if city is not None and city.score >= 0.72:
                        reply = (
                            f"{reply} This looks like Hong Kong: {city.label}."
                        )
            return reply
        if request.intent is Intent.CITY:
            return await self._describe_city(text)
        if request.intent is Intent.SURFACE:
            return await self._describe_surface()
        if request.intent is Intent.ROUTE:
            return self._route_reply(request)
        if request.intent is Intent.MOTION:
            return self._describe_motion(request)
        if request.intent is Intent.ACTIVITY:
            return await self._describe_activity(request, text)
        if request.intent is Intent.LIGHT:
            return await self._describe_light()
        if request.intent is Intent.GROUND:
            return await self._describe_ground()
        if request.intent is Intent.FLOOR:
            return await self.read_floor_sign()
        if request.intent is Intent.COUNT:
            count_request = request
            if not request.target:
                reference = self.memory.count_referent()
                if reference is not None and reference.label:
                    count_request = Request(
                        Intent.COUNT,
                        target=reference.label,
                        reference=reference.label,
                    )
            if not count_request.target:
                return await self._describe_count(count_request)
            self.memory.remember_query(count_request.target)
            reply = await self._describe_count(count_request)
            canonical = canonical_object(count_request.target or "") or (
                count_request.target or "count"
            )
            self.memory.remember(
                Referent(
                    kind="count",
                    label=canonical,
                    detail=reply,
                ),
                primary=False,
            )
            return reply
        if request.intent is Intent.TIME:
            return self._describe_time()
        if request.intent is Intent.BRIGHTNESS:
            return self._describe_brightness(request, text)
        if request.intent is Intent.CROWD:
            return self._describe_crowd()
        if request.intent is Intent.ALARM_STATUS:
            is_on = bool(self.settings.alerts_enabled)
            actual = "on" if is_on else "off"
            asked = request.target or "on"
            prefix = "Yes" if asked == actual else "No"
            return f"{prefix}, the alarm is {actual}."
        if request.intent is Intent.WAKE_STATUS:
            is_on = bool(self.settings.wake_enabled)
            actual = "on" if is_on else "off"
            asked = request.target or "on"
            prefix = "Yes" if asked == actual else "No"
            return f"{prefix}, wake up is {actual}."
        if request.intent is Intent.ALARM:
            turn_on = request.target != "off"
            self.settings.alerts_enabled = turn_on
            self.apply_settings(self.settings)
            if not turn_on:
                self._alerting = False
                await self.speaker.silence_alerts()
            self.status = "alarm on" if turn_on else "alarm off"
            self._notify()
            return "Alarm on." if turn_on else "Alarm off."
        if request.intent is Intent.WAKE:
            turn_on = request.target != "off"
            self.settings.wake_enabled = turn_on
            if not turn_on:
                self._await_command_until = 0.0
            self.apply_settings(self.settings)
            self.status = "wake up on" if turn_on else "wake up off"
            self._notify()
            return "Wake up on." if turn_on else "Wake up off."
        if request.intent is Intent.READ:
            return await self._handle_read(request, text)
        if request.intent is Intent.REASON:
            return await self._handle_reason(request, text)
        if request.intent is Intent.SIGN:
            room_kind = room_check_kind(text)
            if room_kind is not None:
                return await self._handle_room_check(room_kind)
            return await self._handle_sign(request, text)
        if request.intent is Intent.PLACE:
            return await self._handle_place(request, text)
        if request.intent is Intent.CHECK:
            room_kind = room_check_kind(text)
            if room_kind is not None:
                return await self._handle_room_check(room_kind)
            return await self._locate(self._target_for(request), yes_no=True)
        if request.intent is Intent.LOCATE:
            return await self._locate(self._target_for(request), yes_no=False)
        if request.intent is Intent.DESCRIBE:
            target = None if bare_identify else self._target_for(request)
            if target is None and referent is not None:
                target = referent.label
            target_words = set((target or "").lower().split())
            sign_words = {
                "sign",
                "signs",
                "exit",
                "exits",
                "entrance",
                "entrances",
                "station",
                "stations",
                "platform",
                "platforms",
                "mtr",
            }
            if target and (
                target_words & sign_words or "bus stop" in target.lower()
            ):
                intent = (
                    Intent.PLACE
                    if target_words & {"station", "stations", "mtr"}
                    or "bus" in target.lower()
                    else Intent.SIGN
                )
                return await self._run_harness(
                    Request(intent, target=target), text
                )
            # Keep the user's wording: "what colour is the cup?" must reach the
            # VLM as that question, not be flattened to "describe the cup".
            spoken = normalize(text)
            full_frame = (
                any(phrase in spoken for phrase in ROOM_PHRASES)
                or asks_room_identity(text)
                or asks_place_contents(text)
                or any(
                    word in spoken
                    for word in ("picture", "photo", "image", "view")
                )
            )
            return await self._describe(
                target, text, full_frame=full_frame, referent=referent
            )
        if request.intent is Intent.STOP:
            # Stop is a state change, not a question: a short earcon confirms
            # it, and speaking "Stopped." would be picked up by the always-on
            # microphone and could re-trigger itself.
            self.stop_listening()
            self._cancel_search()
            self.navigation.cancel()
            await self.speaker.stop()
            self._alerting = False
            await self.speaker.earcon(
                self.earcons.ping(), volume=self.settings.alert_volume
            )
            return "Stopped."
        if request.intent is Intent.MUTE:
            self.settings.alerts_enabled = False
            self.apply_settings(self.settings)
            await self.speaker.silence_alerts()
            return "Alerts muted."
        if request.intent is Intent.HELP:
            return HELP_TEXT
        if request.intent is Intent.FIND:
            return "What are you looking for?"
        return await self._answer_question(text)

    # --------------------------------------------------------------- navigation

    def _route_reply(self, request: Request) -> str:
        """Resolve a destination and start the route dialogue.

        The destination is kept as spoken; ``NavigationSession`` owns place
        resolution, ambiguity questions, confirmation and turn cues.
        """
        destination = (request.destination or "").strip()
        if not destination and request.reference:
            reference = request.reference
            if reference in {"this place", "that place"}:
                reference = reference.split()[0]
            referent = self.memory.resolve(reference)
            # "take me there" should not resolve to the last cup. Only a place
            # or a sign is a usable destination.
            if referent is not None and referent.kind in {"place", "sign"}:
                destination = referent.label
        reply = self.navigation.begin(destination)
        if reply.kind == "route":
            self._nav_last_tick = time.monotonic()
        self.status = self.navigation.status_line()
        return reply.text

    def _describe_motion(self, request: Request) -> str:
        """Answer "is that car moving?" from the track history."""
        motions = self.scene.motions
        if not motions:
            return "I don't have enough frames to tell what is moving."
        target = self._target_for(request)
        wanted = canonical_target(target) if target else None
        if wanted:
            matches = [
                motion
                for motion in motions
                if motion.label == wanted
                or canonical_target(motion.label) == wanted
            ]
            if not matches:
                return f"I don't see a {speakable(wanted)}."
            motion = min(matches, key=lambda item: item.distance_m or 1e9)
        else:
            moving = [motion for motion in motions if motion.moving]
            if not moving:
                return "I don't see anything moving."
            motion = min(moving, key=lambda item: item.distance_m or 1e9)

        label = speakable(motion.label)
        where = {
            "left": "on your left",
            "right": "on your right",
            "ahead": "ahead",
        }[motion.position]
        distance = distance_speech(motion.distance_m)
        if not motion.moving:
            distance_part = f", {distance}," if distance else ","
            return f"The {label} is not moving{distance_part} {where}."
        if motion.approaching:
            phrase = "is coming toward you"
        elif motion.direction in {"left", "right"}:
            phrase = f"is moving {motion.direction}"
        elif motion.direction == "away":
            phrase = "is moving away"
        else:
            phrase = "is moving"
        distance_part = f", {distance}," if distance else ","
        return f"The {label} {phrase}{distance_part} {where}."

    async def _describe_activity(self, request: Request, text: str = "") -> str:
        """Answer "what is that person doing?" from pose rules, else the VLM."""
        activities = self.scene.activities
        people = [
            detection
            for detection in self.scene.detections
            if detection.label == "person"
        ]
        if not people:
            return "I don't see a person."
        referent = self._referent_for(request, text)
        person: Detection | None = None
        if referent is not None and referent.kind in {"person", "object"}:
            person = self._detection_for_referent(referent, "person")
        if person is None:
            person = self._focus_detection(people)

        activity = None
        if activities:
            if person is not None:
                matching = [
                    item
                    for item in activities
                    if self._box_iou(item.box, person.box) >= 0.2
                ]
                if matching:
                    activity = max(matching, key=lambda item: item.confidence)
            elif referent is None:
                activity = max(activities, key=lambda item: item.confidence)

        if activity is not None and activity.label not in {"", "unknown"}:
            where = {
                "left": "on your left",
                "right": "on your right",
                "ahead": "ahead",
            }[activity.position]
            distance = ""
            if self.last_frame is not None and self.last_frame.image is not None:
                distance = distance_speech(
                    self.camera.distance_m(
                        activity.box,
                        self.last_frame.width,
                        self.last_frame.height,
                    )
                )
            if activity.label == "fallen":
                if activity.confidence >= 0.55:
                    reply = f"The person {where} may have fallen."
                else:
                    reply = "I can't tell whether the person has fallen."
            else:
                verb = {
                    "walking": "walking",
                    "standing": "standing",
                    "sitting": "sitting",
                    "waving": "waving",
                }.get(activity.label, activity.label)
                distance_part = f", {distance}," if distance else ","
                reply = f"The person {where}{distance_part} is {verb}."
            if person is not None:
                self._remember_person(person, reply)
            return reply

        # Pose rules abstained (weak/ambiguous keypoints or no pose model).
        # A real VLM can still give one simple sentence about the person crop.
        frame = self.last_frame
        if (
            self.describer.name != "fake"
            and not self.describer.error
            and frame is not None
            and frame.image is not None
        ):
            crop = self._crop(frame, person) if person is not None else frame.image
            question = (
                (text or "What is the person doing?").strip()
                + " Answer in one simple sentence, at most 12 words. Only "
                "describe what is clearly visible."
            )
            question = self._with_memory_context(question)
            await self.speaker.earcon(
                self.earcons.ping(), volume=self.settings.alert_volume
            )
            try:
                answer = await self._run_model(
                    lambda: self.describer.describe(
                        DescribeRequest(
                            image=crop,
                            question=question,
                            hint="person",
                            detail=self.settings.vlm_detail,
                        )
                    ),
                    30.0,
                )
            except ModelBusyError:
                return "I'm still working on the last picture. Please wait."
            except DescriberError:
                answer = ""
            except Exception:
                traceback.print_exc()
                answer = ""
            if answer and not self._unusable_description(answer):
                if person is not None:
                    self._remember_person(person, answer)
                return answer
        return "I can't tell what the person is doing."

    async def _describe_light(self) -> str:
        """Read the pedestrian signal; never turn a colour into permission."""
        frame = self.last_frame
        if frame is None or frame.image is None:
            return "I don't have a picture right now."
        if not self.traffic_light.available():
            return "Traffic-light reading is not available on this device."
        lights = [
            detection
            for detection in self.scene.detections
            if detection.label == "traffic light"
        ]
        if not lights:
            return "I don't see a traffic light."
        detection = max(
            lights, key=lambda item: item.box.width * item.box.height
        )
        crop = self._crop(frame, detection)
        try:
            reading = await asyncio.to_thread(self.traffic_light.classify, crop)
        except Exception:  # pragma: no cover - model/IO failure
            traceback.print_exc()
            return "I can't read the traffic light right now."
        if reading.state is LightState.RED:
            return "The signal looks red. Wait."
        if reading.state is LightState.GREEN:
            return (
                "The signal looks green, but check that the traffic has "
                "actually stopped before you cross."
            )
        if reading.state is LightState.YELLOW:
            return "The signal looks yellow. Wait."
        return "I can't read the signal clearly. Treat it as red."

    async def _describe_ground(self) -> str:
        """Answer step/kerb questions from a relative depth profile."""
        frame = self.last_frame
        if frame is None or frame.image is None:
            return "I don't have a picture right now."
        if not self.depth.available():
            return "Ground checking is not available on this device."
        try:
            depth = await asyncio.to_thread(self.depth.estimate, frame.image)
        except Exception:  # pragma: no cover - model/IO failure
            traceback.print_exc()
            depth = None
        if depth is None:
            return "I can't check the ground right now."
        cue = analyze_depth(depth)
        if cue.kind == "edge_down":
            return (
                "The ground may drop ahead. There could be a step or a kerb "
                "down; approach slowly."
            )
        if cue.kind == "rise":
            return (
                "The ground may rise ahead. There could be a step or an "
                "obstacle; approach slowly."
            )
        if cue.kind == "flat":
            return (
                "The ground in front looks level from here, but I can't "
                "measure a kerb or a slope reliably."
            )
        return "I can't tell whether the ground changes ahead."

    # ------------------------------------------------- counting / time / scene state

    @staticmethod
    def _plural(word: str) -> str:
        lowered = word.lower()
        if lowered in {"person", "people"}:
            return "people"
        if lowered.endswith(("s", "x", "z", "ch", "sh")):
            return word if lowered.endswith("s") else word + "es"
        if lowered.endswith("y") and len(word) > 1 and word[-2].lower() not in "aeiou":
            return word[:-1] + "ies"
        return word + "s"

    async def _describe_count(self, request: Request) -> str:
        """Count matching boxes, including a zoomed pass for small objects."""
        target = request.target or ""
        if not target:
            return "What should I count?"
        canonical = canonical_object(target) or target.lower()
        label = "person" if canonical == "person" else speakable(canonical)
        noun = label if label else target
        plural = self._plural(noun)
        frame = self.last_frame
        fine: list[Detection] = []
        if frame is not None and frame.image is not None:
            fine = await self._fine_scan(target)
        detections = (
            merge_detections(list(self.scene.detections) + list(fine))
            if fine
            else list(self.scene.detections)
        )
        matches: list[Detection] = []
        for detection in detections:
            detected = canonical_object(detection.label) or detection.label
            spoken = canonical_object(speakable(detection.label)) or speakable(
                detection.label
            )
            if canonical in {detected, spoken}:
                matches.append(detection)
        uncertain = False
        if matches and frame is not None and self.clip.available():
            verified_matches: list[Detection] = []
            for detection in matches:
                if detection.score < self.UNCERTAIN_SCORE:
                    verified, certain = await self._detection_check(
                        target, detection, frame
                    )
                    if not verified:
                        continue
                    if not certain:
                        uncertain = True
                    verified_matches.append(detection)
                else:
                    verified_matches.append(detection)
            matches = verified_matches
        else:
            uncertain = any(
                detection.score < self.UNCERTAIN_SCORE
                for detection in matches
            )
        if not matches:
            if fine:
                return (
                    f"I don't see any {plural} from here, even after a zoomed "
                    "scan. Try panning slowly or steadying the camera rather "
                    "than moving closer."
                )
            return f"I don't see any {plural}."
        count = len(matches)
        word = noun if count == 1 else plural
        if uncertain:
            return f"I am not sure, but it could be {count} {word}."
        verb = "is" if count == 1 else "are"
        return f"There {verb} {count} {word}."

    @staticmethod
    def _describe_time() -> str:
        clock = time.strftime("%I:%M %p", time.localtime()).lstrip("0")
        return f"It is {clock}."

    def _describe_brightness(self, request: Request, text: str = "") -> str:
        frame = self.last_frame
        if frame is None or frame.image is None:
            return "I don't have a picture right now."
        image = frame.image
        if image.ndim == 2:
            gray = image.astype(np.float32)
        else:
            b = image[:, :, 0].astype(np.float32)
            g = image[:, :, 1].astype(np.float32)
            r = image[:, :, 2].astype(np.float32)
            gray = 0.114 * b + 0.587 * g + 0.299 * r
        brightness = float(np.mean(gray))
        if brightness < 45.0:
            level = "dark"
        elif brightness < 105.0:
            level = "dim"
        else:
            level = "bright"
        lowered = normalize(text)
        asked = next(
            (word for word in ("bright", "dark", "dim") if word in lowered),
            None,
        )
        if asked is not None:
            yes = level == asked
            return f"{'Yes' if yes else 'No'}, it looks {level} here."
        return f"It looks {level} here."

    def _describe_crowd(self) -> str:
        frame = self.last_frame
        if frame is None or frame.image is None:
            return "I don't have a picture right now."
        people = [
            detection
            for detection in self.scene.detections
            if detection.label == "person"
        ]
        count = len(people)
        if count == 0:
            return "No, it does not look crowded: I don't see anyone."
        confident = sum(
            1
            for detection in people
            if detection.score >= self.UNCERTAIN_SCORE
        )
        # One marginal person in a clearly populated/mostly-confident frame
        # should not make the whole crowd answer sound unsure.
        uncertain = confident == 0 or (count > 1 and confident * 2 < count)
        word = "person" if count == 1 else "people"
        if uncertain:
            return (
                f"I am not sure, but it could be crowded: I can see {count} {word}."
            )
        if count >= 4:
            return f"Yes, it looks crowded: I can see {count} people."
        return f"No, it does not look crowded: I can see {count} {word}."

    # ----------------------------------------------------------- reading / reason

    def _mentioned_detection(self, text: str) -> Detection | None:
        """Only a detection whose label is explicitly named in the question."""
        lowered = normalize(text)
        for detection in self.scene.detections:
            for label in (detection.label, speakable(detection.label)):
                if label and label.lower() in lowered:
                    return detection
        return None

    async def _read_from_ocr(self, image) -> list:
        if not self.text_reader.available():
            return []
        return await asyncio.to_thread(self.text_reader.read, image)

    async def _handle_read(self, request: Request, text: str) -> str:
        """OCR-first reading: labels, dates, mail, menus, screens, plates."""
        frame = self.last_frame
        if frame is None or frame.image is None:
            return "I don't have a picture right now."
        if self.text_reader.available():
            try:
                lines = await self._read_from_ocr(frame.image)
            except Exception:  # pragma: no cover - optional OCR failure
                traceback.print_exc()
                lines = []
            answer = answer_read_question(text, lines, request.target)
            if answer:
                print(
                    f"[ocr] {join_text(lines)[:120]!r} -> {answer!r}",
                    flush=True,
                )
                self.memory.remember(
                    Referent(
                        kind="text",
                        label=request.target or "text",
                        detail=answer,
                    )
                )
                return answer
        # No OCR text: the VLM can still reason about a picture of a label,
        # screen or package, but it is the slower fallback.
        if self.describer.name == "fake" or self.describer.error:
            if not self.text_reader.available():
                return "Text reading is not available on this device."
            return "I can't read any text clearly. Move closer and hold steady."

        detection = self._mentioned_detection(text)
        crop = self._crop(frame, detection) if detection else frame.image
        question = (
            f"{text.strip()} Answer in one short sentence, at most 15 words. "
            "If there is readable text, read the key words; if not, say what "
            "is visible. Never guess."
        )
        await self.speaker.earcon(
            self.earcons.ping(), volume=self.settings.alert_volume
        )
        try:
            answer = await self._run_model(
                lambda: self.describer.describe(
                    DescribeRequest(
                        image=crop,
                        question=question,
                        hint=detection.label if detection else None,
                        detail=self.settings.vlm_detail,
                    )
                ),
                30.0,
            )
        except ModelBusyError:
            return "I'm still working on the last picture. Please wait."
        except DescriberError:
            answer = ""
        except Exception:
            traceback.print_exc()
            answer = ""
        if not answer:
            return "I can't read any text clearly. Move closer and hold steady."
        return answer

    async def _handle_reason(self, request: Request, text: str) -> str:
        """VLM reasoning for colour/stain/clothing/appliance/location checks."""
        frame = self.last_frame
        if frame is None or frame.image is None:
            return "I don't have a picture right now."
        if self.describer.name == "fake" or self.describer.error:
            return (
                "I can't reason about this picture without the vision model."
            )
        lowered = normalize(text)
        # A spatial question ("what's behind this person?") needs the whole
        # frame; cropping the named object would cut off the answer.
        relational = any(
            phrase in lowered
            for phrase in (
                "behind",
                "next to",
                "beside",
                "under",
                "below",
                "underneath",
                "above",
                "over",
                "around",
                "across from",
                "to the left of",
                "to the right of",
                "in front of",
                " near ",
            )
        )
        referent = self._referent_for(request, text)
        if relational:
            detection = None
        elif referent is not None and referent.kind in {"person", "object"}:
            detection = self._detection_for_referent(referent)
            if detection is None:
                people = [
                    item
                    for item in self.scene.detections
                    if item.label == "person"
                ]
                detection = self._focus_detection(people) if people else None
        elif set(lowered.split()) & {
            "he",
            "him",
            "she",
            "her",
            "they",
            "them",
            "person",
            "man",
            "woman",
            "boy",
            "girl",
            "guy",
            "lady",
        }:
            people = [
                item
                for item in self.scene.detections
                if item.label == "person"
            ]
            detection = self._focus_detection(people) if people else None
        else:
            detection = self._mentioned_detection(text)
        crop = self._crop(frame, detection) if detection else frame.image
        caution = ""
        if any(
            word in lowered
            for word in (
                "stove",
                "oven",
                "iron",
                "locked",
                "blinds",
                "curtains",
                "store open",
                "shop open",
                "door",
                "window",
                "clean",
                "dirty",
                "spill",
                "spills",
                "floor",
            )
        ):
            caution = (
                " If the state is not clearly visible, say you cannot tell; "
                "do not guess."
            )
        question = (
            f"{text.strip()} Answer about the image in one short sentence, at "
            f"most 15 words. Only say what is clearly visible.{caution}"
        )
        question = self._with_memory_context(question)
        await self.speaker.earcon(
            self.earcons.ping(), volume=self.settings.alert_volume
        )
        try:
            answer = await self._run_model(
                lambda: self.describer.describe(
                    DescribeRequest(
                        image=crop,
                        question=question,
                        hint=detection.label if detection else None,
                        detail=self.settings.vlm_detail,
                    )
                ),
                30.0,
            )
        except ModelBusyError:
            return "I'm still working on the last picture. Please wait."
        except DescriberError:
            answer = ""
        except Exception:
            traceback.print_exc()
            answer = ""
        if not answer:
            return "I can't tell from this picture."
        self._remember_reason_result(text, answer, detection, referent)
        return answer

    # ----------------------------------------------------------- sign / place

    async def _handle_sign(self, request: Request, text: str) -> str:
        return await self._run_harness(request, text)

    async def _handle_place(self, request: Request, text: str) -> str:
        return await self._run_harness(request, text)

    def _clip_compare(
        self,
        image,
        positive: tuple[str, ...],
        negative: tuple[str, ...],
    ) -> tuple[float, float] | None:
        """Text-prompt fallback when the image gallery is unsure."""
        if not self.clip.available():
            return None
        try:
            embedding = self.clip.encode_image(image)
            best_positive = max(
                float(np.dot(embedding, self.clip.embed_text(prompt)))
                for prompt in positive
            )
            best_negative = max(
                float(np.dot(embedding, self.clip.embed_text(prompt)))
                for prompt in negative
            )
            return best_positive, best_negative
        except Exception:  # pragma: no cover - optional CLIP failure
            traceback.print_exc()
            return None

    async def _surface_context(self) -> str:
        match = await self._gallery_classify({"promenade", "road"})
        if match is not None and match.confident:
            if match.kind == "promenade":
                return "This looks like a waterfront promenade, not a road."
            if match.kind == "road":
                return (
                    "This looks like a road or street; stay on the pavement "
                    "and use the crossing."
                )
        if match is None or match.score < 0.40:
            return ""
        frame = self.last_frame
        if frame is None or frame.image is None:
            return ""
        pair = await asyncio.to_thread(
            self._clip_compare,
            frame.image,
            (
                "a waterfront promenade with a railing and the sea",
                "a paved promenade beside the harbour",
                "a seaside walkway",
            ),
            (
                "a road with cars and lane markings",
                "a busy street with traffic",
                "a multi-lane road",
            ),
        )
        if pair is not None:
            promenade_score, road_score = pair
            if promenade_score > road_score + 0.03:
                return "This looks like a waterfront promenade, not a road."
            if road_score > promenade_score + 0.03:
                return (
                    "This looks like a road or street; stay on the pavement "
                    "and use the crossing."
                )
        return ""

    async def _describe_surface(self) -> str:
        match = await self._gallery_classify({"promenade", "road"})
        if match is not None and match.confident:
            if match.kind == "promenade":
                return "This looks like a waterfront promenade, not a road."
            if match.kind == "road":
                return (
                    "This looks like a road or street; stay on the pavement "
                    "and use the crossing."
                )
        reading = await self._surface_shares()
        if reading is not None:
            if reading.kind == "road":
                return (
                    "The lower view looks mostly like road. Stay on the "
                    "pavement and use a crossing."
                )
            if reading.kind == "pavement":
                return (
                    "The lower view looks like pavement or a path, but watch "
                    "for kerbs, steps and vehicles."
                )
            if reading.kind == "stairs":
                return "The lower view looks like steps or a stairway. Use the handrail."
            if reading.kind == "indoor":
                return "The lower view looks like an indoor floor."
        return (
            "I can't tell whether this is a road or a promenade. Look for a "
            "railing and the water, or lane markings and vehicles."
        )

    async def _surface_shares(self):
        frame = self.last_frame
        if (
            frame is None
            or frame.image is None
            or not self.surface.available()
        ):
            return None
        try:
            return await asyncio.to_thread(self.surface.analyze, frame.image)
        except Exception:  # pragma: no cover - model/IO failure
            traceback.print_exc()
            return None

    async def _gallery_classify(self, kinds: set[str]):
        frame = self.last_frame
        if (
            frame is None
            or frame.image is None
            or not self.gallery.available()
            or not self.clip.available()
        ):
            return None
        try:
            return await asyncio.to_thread(
                self.gallery.classify, frame.image, self.clip, kinds
            )
        except Exception:  # pragma: no cover - model/IO failure
            traceback.print_exc()
            return None

    async def _gallery_best(self, kind: str | None = None, kinds=None):
        frame = self.last_frame
        if (
            frame is None
            or frame.image is None
            or not self.gallery.available()
            or not self.clip.available()
        ):
            return None
        try:
            return await asyncio.to_thread(
                self.gallery.best, frame.image, self.clip, kind, 0.35, kinds
            )
        except Exception:  # pragma: no cover - model/IO failure
            traceback.print_exc()
            return None

    async def _run_harness(self, request: Request, text: str) -> str:
        frame = self.last_frame
        if frame is None or frame.image is None:
            return "I don't have a picture right now."
        # A yellow pole is not automatically a bus stop. Check every path that
        # can reach the place harness, including "describe the bus stop", not
        # just the explicit PLACE intent.
        if request.intent is Intent.PLACE and request.target == "bus stop":
            match = await self._gallery_classify({"bus_stop", "lamp"})
            if match is not None and match.confident and match.kind == "lamp":
                return "That looks like a street lamp, not a bus stop."
        schema = schema_for(request, text, self.memory)
        await self.speaker.earcon(
            self.earcons.ping(), volume=self.settings.alert_volume
        )
        try:
            result = await self._run_model(
                lambda: self.harness.run(schema, frame.image), 45.0
            )
        except ModelBusyError:
            return "I'm still working on the last picture. Please wait."
        except asyncio.TimeoutError:
            return "The sign models are taking too long. Please try again."
        except Exception:
            traceback.print_exc()
            return "I couldn't read that sign."

        self.last_harness = result
        print(
            f"[harness] {' | '.join(step.result for step in result.steps)} "
            f"-> {result.text!r}",
            flush=True,
        )
        answer = result.text
        if self._unreadable_sign(answer):
            visible = await self._ocr_visible_text(frame.image)
            if visible:
                answer = f"I can read: {visible}."
        if result.sign is not None:
            self.memory.remember(
                Referent(
                    kind="sign",
                    label=result.sign.label,
                    position=result.position,
                    detail=answer,
                )
            )
        if result.place:
            self.memory.remember(
                Referent(
                    kind="place",
                    label=result.place,
                    position=result.position,
                    detail=answer,
                )
            )
        return answer or "I couldn't read that sign."

    # ---------------------------------------------------------------- describe

    def _focus_detection(self, detections: list[Detection]) -> Detection | None:
        """Prefer a centred object; otherwise the largest one."""
        if not detections:
            return None
        pool = detections
        frame = self.last_frame
        if frame is not None and frame.width > 0 and frame.height > 0:
            width, height = float(frame.width), float(frame.height)
            centre_x = width / 2.0
            centre_y = height / 2.0

            def central(item: Detection) -> bool:
                box = item.box
                contains_centre = (
                    box.x1 <= centre_x <= box.x2
                    and box.y1 <= centre_y <= box.y2
                )
                cx = box.center_x / width
                cy = box.center_y / height
                in_central_band = (
                    1.0 / 3.0 <= cx <= 2.0 / 3.0
                    and 1.0 / 3.0 <= cy <= 2.0 / 3.0
                )
                return contains_centre or in_central_band

            centred = [item for item in detections if central(item)]
            if centred:
                pool = centred
        return max(
            pool,
            key=lambda item: item.box.width * item.box.height,
        )

    def _pick_detection(self, target: str | None) -> Detection | None:
        if not self.scene.detections:
            return None
        if target is None:
            # "What is this?" focuses on an object at the camera centre when
            # one is there (the user is pointing the camera at it); otherwise
            # the largest detected object is the main subject.
            return self._focus_detection(self.scene.detections)
        wanted = canonical_target(target)
        matches: list[Detection] = []
        best_score = 0.0
        for detection in self.scene.detections:
            # Compare the COCO label and its spoken form: memory may hold
            # "screen" while the detector label is "tv".
            score = max(
                SequenceMatcher(None, detection.label, wanted).ratio(),
                SequenceMatcher(None, speakable(detection.label), wanted).ratio(),
            )
            if wanted in detection.label or detection.label in wanted:
                score = max(score, 0.9)
            if score > best_score + 1e-9:
                best_score, matches = score, [detection]
            elif abs(score - best_score) <= 1e-9:
                matches.append(detection)
        if best_score < 0.6 or not matches:
            return None
        if len(matches) > 1:
            return self._focus_detection(matches)
        return matches[0]

    async def _answer_question(self, text: str) -> str:
        """VLM fallback for free-form questions about the current picture.

        Rules still win for the fixed intents; this only runs when nothing
        matched and the describer is a real model. With the template describer
        the app keeps the old "I didn't catch that" behaviour.
        """
        frame = self.last_frame
        if (
            self.describer.name == "fake"
            or frame is None
            or frame.image is None
            or not looks_like_question(text)
        ):
            return self._unknown_reply(text)

        detection = self._detection_for_question(text)
        crop = self._crop(frame, detection) if detection else frame.image
        await self.speaker.earcon(
            self.earcons.ping(), volume=self.settings.alert_volume
        )
        try:
            answer = await self._run_model(
                lambda: self.describer.describe(
                    DescribeRequest(
                        image=crop,
                        question=text,
                        hint=detection.label if detection else None,
                        detail=self.settings.vlm_detail,
                    )
                ),
                30.0,
            )
        except ModelBusyError:
            return "I'm still working on the last picture. Please wait."
        except DescriberError:
            answer = ""
        except Exception:
            traceback.print_exc()
            answer = ""
        return answer or self._unknown_reply(text)

    def _unknown_reply(self, text: str) -> str:
        """Say what was heard; it separates "bad microphone" from "bad intent"."""
        heard = " ".join((text or "").split()).strip()
        if not heard:
            return UNKNOWN_TEXT
        return (
            f"Sorry, I didn't catch that. I heard: {heard}. "
            "Say help for a list of commands."
        )

    @staticmethod
    def _unusable_description(text: str) -> bool:
        lowered = (text or "").lower()
        return any(
            phrase in lowered
            for phrase in (
                "not clearly visible",
                "cannot see",
                "can't see",
                "no image",
                "not enough",
                "unable to describe",
            )
        )

    async def _clip_position(
        self, target: str, threshold: float | None = None
    ) -> tuple[str, float] | None:
        """Open-vocabulary lookup: (position, score) or None.

        The text embedding is cached; one image-tower pass scores the frame and
        a second pass over three strips localises it. Perception is frozen for
        the ~0.3-0.5 s each pass takes, so the two models do not fight.
        """
        frame = self.last_frame
        if frame is None or frame.image is None or not self.clip.available():
            return None
        if self._describe_active:
            # A VLM/harness call already owns the model slot; do not clear its
            # flag when this shorter CLIP pass finishes.
            return None
        self._describe_active = True
        try:
            query = canonical_object(target) or target
            embedding = await asyncio.to_thread(self.clip.embed_text, query)
            cutoff = (
                self.settings.clip_threshold
                if threshold is None
                else threshold
            )
            score = await asyncio.to_thread(
                self.clip.score, frame.image, embedding
            )
            if score >= cutoff:
                position, _ = await asyncio.to_thread(
                    self.clip.best_strip, frame.image, embedding
                )
                return position, score
            # Whole-frame CLIP downsizes and center-crops, so a small or
            # off-centre object can score low there but high in a zoomed tile.
            best_tile = getattr(self.clip, "best_tile", None)
            if callable(best_tile):
                position, tile_score = await asyncio.to_thread(
                    best_tile, frame.image, embedding
                )
                if tile_score >= cutoff:
                    return position, tile_score
            return None
        except Exception:
            traceback.print_exc()
            return None
        finally:
            self._describe_active = False

    async def _detection_check(
        self, target: str, detection: Detection, frame: Frame
    ) -> tuple[bool, bool]:
        """Return (verified, certain) for one detector box."""
        exact = canonical_target(target) == detection.label
        if exact and detection.score >= self.UNCERTAIN_SCORE:
            return True, True
        if not self.clip.available():
            return True, exact and detection.score >= self.UNCERTAIN_SCORE
        try:
            embedding = await asyncio.to_thread(
                self.clip.embed_text, canonical_target(target) or target
            )
            score = await asyncio.to_thread(
                self.clip.score, self._crop(frame, detection), embedding
            )
        except Exception:
            traceback.print_exc()
            return True, exact and detection.score >= self.UNCERTAIN_SCORE
        threshold = max(0.15, self.settings.clip_threshold * 0.75)
        verified = score >= threshold
        # Both models should agree for a confident answer: a low YOLO box
        # confirmed by a strong CLIP score is enough, a marginal CLIP score
        # keeps the answer hedged ("It could be...").
        certain = verified and (
            score >= self.settings.clip_threshold
            or detection.score >= self.UNCERTAIN_SCORE
        )
        print(
            f"[verify] {target!r}: yolo {detection.label} "
            f"{detection.score:.2f}, clip {score:.2f} "
            f"({'keep' if verified else 'reject'}"
            f"{', certain' if certain else ', uncertain'})",
            flush=True,
        )
        return verified, certain

    async def _detection_verified(
        self, target: str, detection: Detection, frame: Frame
    ) -> bool:
        verified, _certain = await self._detection_check(target, detection, frame)
        return verified

    async def _locate(self, target: str | None, yes_no: bool) -> str:
        """Answer "is there a cup?" / "where is the cup?" from live frames.

        Three attempts over ~0.75 s: a detector can miss an object in a single
        frame, especially while the user is holding it up.
        """
        detection = None
        for attempt in range(3):
            detection = self._match(target) if target else None
            if detection is not None:
                break
            if attempt < 2:
                await asyncio.sleep(0.25)

        frame = self.last_frame
        certain = True
        if detection is not None and target and frame is not None:
            verified, certain = await self._detection_check(
                target, detection, frame
            )
            if not verified:
                detection = None
        fine_attempted = False
        if (
            detection is None
            and target
            and frame is not None
            and self._supports_fine_scan()
        ):
            fine_attempted = True
            fine = await self._fine_scan(target)
            candidate = self._match_in(fine, target) if fine else None
            if candidate is not None:
                verified, certain = await self._detection_check(
                    target, candidate, frame
                )
                if verified:
                    detection = candidate
        if detection is None and target and frame is not None:
            clip_hit = await self._clip_position(target)
            if clip_hit is not None:
                position, _score = clip_hit
                clip_uncertain = _score < self.settings.clip_threshold + 0.04
                where = {
                    "left": "on your left",
                    "right": "on your right",
                    "ahead": "ahead",
                }[position]
                wanted = target
                self.memory.remember(
                    Referent(
                        kind="object",
                        label=wanted,
                        position=position,
                        detail=f"open-vocabulary match {_score:.2f}",
                    )
                )
                if yes_no:
                    article = self._article_for(wanted)
                    prefix = f"{article} " if article else ""
                    if clip_uncertain:
                        return (
                            f"It could be {prefix}{wanted}, {where}; "
                            "I am not sure."
                        )
                    return f"Yes, I can see {prefix}{wanted}, {where}."
                if clip_uncertain:
                    return (
                        f"I am not sure, but it could be the {wanted} {where}."
                    )
                return f"The {wanted} is {where}."

        if detection is None or frame is None:
            wanted = target or "anything"
            if wanted in {"anything", "something"}:
                return "I don't see anything in front of me."
            if self._article_for(wanted):
                missing = self._with_article(wanted)
            else:
                missing = f"any {wanted}"
            seen = [self._with_article(item.label) for item in self.scene.items[:2]]
            addition = (
                " I see " + " and ".join(seen) + "." if seen else ""
            )
            reply = f"I don't see {missing} in front of me.{addition}"
            if fine_attempted:
                reply += (
                    " Try panning slowly or steadying the camera rather than "
                    "moving closer."
                )
            return reply

        label = speakable(detection.label)
        distance = self._distance_of(detection, frame)
        very_close = is_very_close(detection.box, frame.height)
        band = Band.CLOSE if very_close else band_from_distance(distance)
        position = position_word(pan_of(detection.box, frame.width))
        self.memory.remember(
            Referent(
                kind="person" if detection.label == "person" else "object",
                label=label,
                box=detection.box,
                position=position,
                distance_m=distance,
                band=band,
            )
        )
        range_speech = (
            "very close"
            if very_close
            else distance_speech(distance) or band.speech
        )
        where = {
            "left": "on your left",
            "right": "on your right",
            "ahead": "ahead",
        }[position]

        if yes_no:
            article = self._article_for(label)
            prefix = f"{article} " if article else ""
            if not certain:
                return (
                    f"It could be {prefix}{label}, {range_speech}, {where}; "
                    "I am not sure."
                )
            return f"Yes, {prefix}{label}, {range_speech}, {where}."
        if not certain:
            return (
                f"I am not sure, but it could be the {label} "
                f"{range_speech}, {where}."
            )
        return f"The {label} is {range_speech}, {where}."

    @staticmethod
    def _article_for(label: str) -> str:
        word = (label or "").strip().lower()
        if word.endswith("s") and not word.endswith(("ss", "us", "is")) and word not in {
            "gas",
            "lens",
            "canvas",
        }:
            return ""
        return "an" if word[:1] in "aeiou" else "a"

    @classmethod
    def _with_article(cls, label: str) -> str:
        article = cls._article_for(label)
        return f"{article} {label}" if article else label

    def _detection_for_question(self, text: str) -> Detection | None:
        """Largest object mentioned in the question, else the largest one."""
        lowered = normalize(text)
        for detection in self.scene.detections:
            for label in (detection.label, speakable(detection.label)):
                if label.lower() in lowered:
                    return detection
        return self._pick_detection(None)

    def _crop(self, frame: Frame, detection: Detection) -> np.ndarray:
        assert frame.image is not None
        height, width = frame.image.shape[:2]
        box = detection.box
        pad_x = box.width * 0.08
        pad_y = box.height * 0.08
        x1 = max(0, int(box.x1 - pad_x))
        y1 = max(0, int(box.y1 - pad_y))
        x2 = min(width, int(box.x2 + pad_x))
        y2 = min(height, int(box.y2 + pad_y))
        return frame.image[y1:y2, x1:x2].copy()

    def _strip_crop(self, frame: Frame, position: str) -> np.ndarray:
        """Crop left/centre/right thirds for an open-vocabulary match."""
        assert frame.image is not None
        width = frame.image.shape[1]
        third = max(1, width // 3)
        if position == "left":
            x1, x2 = 0, min(width, third + third // 4)
        elif position == "right":
            x1, x2 = max(0, 2 * third - third // 4), width
        else:
            x1, x2 = max(0, third - third // 4), min(
                width, 2 * third + third // 4
            )
        return frame.image[:, x1:x2].copy()

    @staticmethod
    def _unreadable_sign(text: str) -> bool:
        lowered = (text or "").lower()
        return any(
            phrase in lowered
            for phrase in (
                "can't",
                "cannot",
                "couldn't",
                "not clearly",
                "no sign",
                "unable to read",
                "i don't see",
            )
        )

    async def _ocr_visible_text(self, image) -> str:
        if not self.text_reader.available():
            return ""
        try:
            lines = await asyncio.to_thread(self.text_reader.read, image)
        except Exception:  # pragma: no cover - optional OCR failure
            traceback.print_exc()
            return ""
        visible = " ".join(
            line.text.strip()
            for line in lines
            if line.confidence >= 0.50 and len(line.text.strip()) >= 2
        )
        return visible[:140]

    async def _describe_city(self, asked: str = "") -> str:
        """Cityscape/skyline: reference gallery first, then the VLM, then OCR."""
        frame = self.last_frame
        if frame is None or frame.image is None:
            return "I don't have a picture right now."

        prefix = ""
        surface = await self._surface_context()
        if surface.startswith("This looks like a waterfront promenade"):
            prefix = f"{surface} "
        elif (
            self.gallery.available()
            and self.clip.available()
        ):
            try:
                matches = await asyncio.to_thread(
                    self.gallery.scores, frame.image, self.clip
                )
                city = next(
                    (
                        match
                        for match in matches
                        if match.kind in {"city", "landmark"}
                        and match.score >= 0.72
                    ),
                    None,
                )
                if city is not None:
                    prefix = f"This looks like Hong Kong: {city.label}. "
            except Exception:  # pragma: no cover - model/IO failure
                traceback.print_exc()

        answer = ""
        if self.describer.name != "fake":
            question = (
                "Describe this city scene in one short sentence: skyline, "
                "buildings, street and any visible signs. Do not guess a "
                "specific place unless a sign is readable."
            )
            await self.speaker.earcon(
                self.earcons.ping(), volume=self.settings.alert_volume
            )
            try:
                answer = await self._run_model(
                    lambda: self.describer.describe(
                        DescribeRequest(
                            image=frame.image,
                            question=question,
                            hint="city street",
                            detail=self.settings.vlm_detail,
                        )
                    ),
                    30.0,
                )
            except ModelBusyError:
                return "I'm still working on the last picture. Please wait."
            except DescriberError:
                answer = ""
            except Exception:
                traceback.print_exc()
                answer = ""

        if not answer:
            answer = "I can't describe the city scene right now."
        if prefix and not answer.startswith(prefix):
            answer = f"{prefix}{answer}"

        visible = await self._ocr_visible_text(frame.image)
        if visible:
            answer = f"{answer} Visible text: {visible}."
        return answer

    async def _run_model(self, func, timeout: float):
        """Run one blocking model call and own the perception-pause flag.

        ``asyncio.to_thread`` cannot be cancelled. On timeout the worker keeps
        running, so ``_describe_active`` must stay true until it actually
        finishes; otherwise perception resumes and a second VLM can start on
        top of the abandoned one. The callback clears the flag on the event
        loop when the worker finally returns.
        """
        if self._describe_active:
            raise ModelBusyError("a model call is already running")
        self._describe_active = True
        task = asyncio.create_task(asyncio.to_thread(func))
        try:
            result = await asyncio.wait_for(asyncio.shield(task), timeout)
        except asyncio.TimeoutError:
            def _clear(done: asyncio.Task) -> None:
                self._describe_active = False
                if not done.cancelled():
                    # Retrieve a late exception so asyncio does not warn.
                    done.exception()

            task.add_done_callback(_clear)
            raise
        except BaseException:
            self._describe_active = False
            raise
        else:
            self._describe_active = False
            return result

    async def _describe(
        self,
        target: str | None,
        asked: str = "",
        full_frame: bool = False,
        referent: Referent | None = None,
    ) -> str:
        frame = self.last_frame
        if frame is None or frame.image is None:
            return "I don't have a picture right now."
        if target and target.strip().lower() in {
            "he",
            "him",
            "she",
            "her",
            "they",
            "them",
            "himself",
            "herself",
            "themselves",
        }:
            target = "person"
        spoken = normalize(asked)
        room_identity = (
            full_frame
            and not asks_place_contents(asked)
            and (
                asks_room_identity(asked)
                or any(phrase in spoken for phrase in ROOM_PHRASES)
            )
        )
        if room_identity:
            target = None
            room = await self._room_match()
            if room is not None and room.confident:
                return f"This looks like {room.label}."
        if referent is not None and not full_frame:
            detection = self._detection_for_referent(referent, target)
            if detection is None:
                detection = self._pick_detection(target)
        else:
            detection = None if full_frame else self._pick_detection(target)
        detection_certain = True
        # A fuzzy label match is not proof. Verify a low-confidence or
        # non-exact crop with MobileCLIP2 before describing it, exactly as
        # LOCATE does; a rejected detection can still be found by the
        # open-vocabulary fallback below.
        if detection is not None and target and not full_frame:
            verified, detection_certain = await self._detection_check(
                target, detection, frame
            )
            if not verified:
                detection = None
        if detection is None and target and not full_frame:
            fine = await self._fine_scan(target)
            candidate = self._match_in(fine, target) if fine else None
            if candidate is not None:
                verified, detection_certain = await self._detection_check(
                    target, candidate, frame
                )
                if verified:
                    detection = candidate
                else:
                    detection_certain = True
        clip_position: str | None = None
        clip_score = 0.0
        if (
            detection is None
            and target
            and not full_frame
            and self.clip.available()
        ):
            clip_hit = await self._clip_position(
                target,
                threshold=max(0.18, self.settings.clip_threshold - 0.02),
            )
            if clip_hit is not None:
                clip_position, clip_score = clip_hit
        if detection is None and target and clip_position is None and not full_frame:
            # "Tell me about the sofa" / "what colour is this shirt?" names
            # something YOLO cannot box or CLIP did not confirm. A real VLM can
            # still answer from the whole frame; with the template describer
            # keep the honest "can't see" reply.
            if self.describer.name != "fake":
                full_frame = True
            else:
                return f"I can't see {self._with_article(target)} in front of me."

        crop = (
            self._crop(frame, detection)
            if detection
            else self._strip_crop(frame, clip_position)
            if clip_position
            else frame.image
        )
        # Preserve a real question ("what colour is the cup?"); for a generic
        # "describe it" the adapter supplies its own short prompt.
        question = (asked or "").strip() or (
            f"Describe the {target} in one short sentence."
            if target
            else "Describe what you see in one short sentence."
        )
        room_context = None
        detector_scene = ""
        if asks_place_contents(asked):
            detector_scene = self._scene_context()
            fine = await self._fine_scan()
            if fine:
                merged = merge_detections(
                    list(self.scene.detections) + list(fine)
                )
                detector_scene = self._scene_context(merged)
            if (
                asks_room_contents(asked)
                or room_kind_from_phrase(asked) is not None
            ):
                room_context = await self._room_match()
            question = (
                f"{question} Describe the main objects visible in the scene "
                "in one or two complete sentences, saying what they are and "
                "where they are. Do not reply with a bare comma-separated "
                "list, and do not describe the room style."
            )
            if room_context is not None and room_context.confident:
                question = (
                    f"{question} Room context: this is {room_context.label}. "
                    "List the visible objects or fixtures for this room."
                )
            if detector_scene:
                question = f"{question} Detector context: {detector_scene}."
        question = self._with_memory_context(question)
        if (
            full_frame
            and not asks_place_contents(asked)
            and any(
                phrase in question.lower()
                for phrase in ("room", "place", "where am i", "where are we")
            )
        ):
            question = (
                "Describe this room or place, not the people. In one short "
                "sentence, name what kind of room or place it is, then at "
                "most one or two key features; do not list every object."
            )
        if self.describer.name != "fake":
            # The VLM needs a few seconds on CPU; acknowledge the request so the
            # user does not think it was ignored.
            await self.speaker.earcon(
                self.earcons.ping(), volume=self.settings.alert_volume
            )
        try:
            answer = await self._run_model(
                lambda: self.describer.describe(
                    DescribeRequest(
                        image=crop,
                        question=question,
                        hint=(
                            detection.label
                            if detection
                            else canonical_object(target or "") or target
                            if clip_position
                            else None
                        ),
                        detail=self.settings.vlm_detail,
                    )
                ),
                30.0,
            )
        except ModelBusyError:
            return "I'm still working on the last picture. Please wait."
        except DescriberError:
            answer = ""
        except Exception:
            traceback.print_exc()
            answer = ""

        if not answer or (
            detection is None and self._unusable_description(answer)
        ):
            answer = ""
        if not answer and clip_position is not None and target:
            where = {
                "left": "on your left",
                "right": "on your right",
            }.get(clip_position, "ahead")
            answer = f"I can see the {target} {where}, but I can't describe it."
        if not answer and detection is None and self.scene.items:
            answer = "This is what I can see. " + describe_items(self.scene.items)
        if not answer:
            # A whole-frame question ("what is this picture?") has no box to
            # fall back to; say the model is unavailable instead of inventing.
            answer = (
                self._template_description(detection, frame)
                if detection
                else NO_MODEL_TEXT
            )
        if (
            answer
            and room_context is not None
            and room_context.confident
            and self._room_answer_conflicts(answer, room_context)
        ):
            fallback = f"This looks like {room_context.label}."
            if detector_scene:
                fallback += f" I can see {detector_scene}."
            answer = fallback
            print(
                f"[room] corrected conflicting VLM room answer -> {answer!r}",
                flush=True,
            )
        uncertain = (
            (detection is not None and not detection_certain)
            or (
                clip_position is not None
                and clip_score
                < max(0.18, self.settings.clip_threshold - 0.02) + 0.04
            )
        )
        if uncertain and answer and not answer.lower().startswith(
            ("it could be", "i am not sure")
        ):
            answer = f"It could be. {answer}"
        if detection is not None:
            kind = "person" if detection.label == "person" else "object"
            self.memory.remember(
                Referent(
                    kind=kind,
                    label=speakable(detection.label),
                    box=detection.box,
                    position=position_word(pan_of(detection.box, frame.width)),
                    distance_m=self._distance_of(detection, frame),
                    band=band_from_ratio(size_ratio(detection.box, frame.height)),
                    detail=answer,
                )
            )
        elif clip_position is not None and target:
            kind = (
                "person"
                if canonical_object(target) == "person"
                else "object"
            )
            self.memory.remember(
                Referent(
                    kind=kind,
                    label=target,
                    position=clip_position,
                    detail=f"open-vocabulary match {clip_score:.2f}",
                )
            )
        return answer

    def _distance_of(self, detection: Detection, frame: Frame) -> float | None:
        return self.camera.distance_m(
            detection.box,
            frame.width,
            frame.height,
            surface_height_m=surface_for(
                detection.label, self.settings.surface_height_m
            ),
        )

    def _template_description(self, detection: Detection, frame: Frame) -> str:
        distance = self._distance_of(detection, frame)
        band = band_from_ratio(size_ratio(detection.box, frame.height))
        pan = pan_of(detection.box, frame.width)
        position = {
            "left": "on your left",
            "right": "on your right",
            "ahead": "ahead",
        }[position_word(pan)]
        range_speech = (
            "very close"
            if is_very_close(detection.box, frame.height)
            else distance_speech(distance) or band.speech
        )
        phrase = f"{speakable(detection.label)}, {range_speech}, {position}"
        hint = ""
        if self.describer.error:
            hint = " The description model is unavailable."
        return f"{phrase}.{hint}"

    # ------------------------------------------------------------------- find

    def _match(self, target: str) -> Detection | None:
        """Fuzzy label match against the current frame (with everyday aliases)."""
        return self._match_in(self.scene.detections, target)

    def _cancel_search(self) -> None:
        self._search_generation += 1
        if self._search_task is not None:
            self._search_task.cancel()
            self._search_task = None

    async def _run_search(self, target: str) -> None:
        generation = self._search_generation
        deadline = time.monotonic() + self.SEARCH_TIMEOUT
        hits = 0
        found: Detection | None = None
        found_position: str | None = None
        frame_height = self.last_frame.height if self.last_frame else 480
        frame_width = self.last_frame.width if self.last_frame else 640

        clip_embedding = None
        clip_attempted = False
        clip_hits = 0
        last_clip_try = 0.0
        last_fine_try = 0.0

        while time.monotonic() < deadline:
            if generation != self._search_generation:
                return
            frame = self.last_frame
            detection = self._match(target)
            if (
                detection is None
                and frame is not None
                and frame.image is not None
                and self._supports_fine_scan()
                and not self._describe_active
                and time.monotonic() - last_fine_try >= 0.5
            ):
                last_fine_try = time.monotonic()
                fine = await self._fine_scan(target)
                candidate = self._match_in(fine, target) if fine else None
                if candidate is not None:
                    verified, _certain = await self._detection_check(
                        target, candidate, frame
                    )
                    if verified:
                        found = candidate
                        hits = self.SEARCH_HITS
            if found is not None and hits >= self.SEARCH_HITS:
                break
            if detection is not None:
                hits += 1
                found = detection
                if hits >= self.SEARCH_HITS:
                    break
            else:
                hits = 0
                found = None

            if found is None and not clip_attempted and self.clip.available():
                clip_attempted = True
                try:
                    clip_embedding = await asyncio.to_thread(
                        self.clip.embed_text, canonical_object(target) or target
                    )
                except Exception:
                    traceback.print_exc()
            if (
                found is None
                and clip_embedding is not None
                and frame is not None
                and frame.image is not None
                and not self._describe_active
                and time.monotonic() - last_clip_try >= 0.4
            ):
                last_clip_try = time.monotonic()
                try:
                    tile_position: str | None = None
                    self._describe_active = True
                    try:
                        score = await asyncio.to_thread(
                            self.clip.score, frame.image, clip_embedding
                        )
                        if score < self.settings.clip_threshold:
                            best_tile = getattr(self.clip, "best_tile", None)
                            if callable(best_tile):
                                tile_position, tile_score = await asyncio.to_thread(
                                    best_tile, frame.image, clip_embedding
                                )
                                if tile_score >= self.settings.clip_threshold:
                                    score = tile_score
                    finally:
                        self._describe_active = False
                    if score >= self.settings.clip_threshold:
                        clip_hits += 1
                        if clip_hits >= self.SEARCH_HITS:
                            self._describe_active = True
                            try:
                                if tile_position is not None:
                                    found_position = tile_position
                                else:
                                    found_position, _ = await asyncio.to_thread(
                                        self.clip.best_strip,
                                        frame.image,
                                        clip_embedding,
                                    )
                            finally:
                                self._describe_active = False
                            break
                    else:
                        clip_hits = 0
                except Exception:
                    traceback.print_exc()
                    clip_hits = 0
            await asyncio.sleep(self.SEARCH_TICK)

        if generation != self._search_generation:
            return

        if found is None and found_position is not None:
            where = {
                "left": "on your left",
                "right": "on your right",
                "ahead": "ahead",
            }[found_position]
            await self.speaker.earcon(
                self.earcons.found(),
                volume=self.settings.alert_volume,
                balance={"left": -0.6, "ahead": 0.0, "right": 0.6}[found_position],
            )
            reply = f"Found the {target}, {where}."
            self.answer = reply
            self.status = "ready"
            self.memory.remember(
                Referent(kind="object", label=target, position=found_position)
            )
            self._notify()
            print(f"[answer] find {target!r} -> {reply!r}", flush=True)
            await self._say(reply)
            return

        if found is None:
            await self.speaker.earcon(
                self.earcons.miss(), volume=self.settings.alert_volume
            )
            reply = f"I don't see the {target}."
        else:
            band = band_from_ratio(size_ratio(found.box, frame_height))
            distance = None
            if self.last_frame is not None:
                distance = self._distance_of(found, self.last_frame)
            pan = pan_of(found.box, frame_width)
            position = position_word(pan)
            where = {
                "left": "on your left",
                "right": "on your right",
                "ahead": "ahead",
            }[position]
            await self.speaker.earcon(
                self.earcons.found(),
                volume=self.settings.alert_volume,
                balance=pan,
            )
            reply = (
                f"Found the {target}, "
                f"{(distance_speech(distance) or band.speech)}, {where}."
            )
            self.memory.remember(
                Referent(
                    kind="object",
                    label=target,
                    box=found.box,
                    position=position,
                    distance_m=distance,
                    band=band,
                )
            )
        self.answer = reply
        self.status = "ready"
        self._notify()
        print(f"[answer] find {target!r} -> {reply!r}", flush=True)
        await self._say(reply)

    # ------------------------------------------------------------------ speech

    async def say(self, text: str) -> None:
        """Public entry point for UI actions (e.g. 'test voice')."""
        await self._say(text)

    async def _say(self, text: str) -> None:
        if not text or not self.settings.speech_enabled:
            return
        # The greeting is fire-and-forget and can overlap an answer. Keep
        # ``speaking`` true until the last queued utterance finishes, or the
        # wake loop starts recording over the tail.
        self._speaking_count += 1
        self.speaking = True
        try:
            await self.speaker.speak(
                text,
                voice=self.settings.voice or DEFAULT_VOICE,
                speed=self.settings.speed,
                volume=self.settings.speech_volume,
            )
        except TtsError as exc:
            self.status = f"speech unavailable: {exc}"
        except Exception:
            traceback.print_exc()
        finally:
            self._last_spoken = normalize(text)
            self._last_spoken_at = time.monotonic()
            self._speaking_count = max(0, self._speaking_count - 1)
            self.speaking = self._speaking_count > 0
            self._speech_cooldown_until = time.monotonic() + 0.6

    # ---------------------------------------------------------------- settings

    def apply_settings(self, settings: Settings) -> Settings:
        previous_describer = self._applied.describer
        previous_asr = self._applied.asr_backend
        previous_wake = self._applied.wake_enabled
        previous_style = self._applied.alert_style
        previous_alerts = self._applied.alerts_enabled
        previous_motion = self._applied.motion_backend
        previous_ocr = self._applied.ocr_backend
        self.settings = settings.normalized()
        self.camera = self._camera_from(self.settings)
        self.monitor.camera = self.camera
        self.monitor.corridor = self.settings.corridor
        self.monitor.min_size_ratio = self.settings.min_size_ratio
        self.monitor.close_m = self.settings.alert_close_m
        self.monitor.near_m = self.settings.alert_near_m
        self.clip.threshold = self.settings.clip_threshold
        self.harness.clip_threshold = self.settings.clip_threshold
        self.navigation.speed_mps = self.settings.nav_speed_mps
        self.navigation.floors.floor_height_m = self.settings.nav_floor_height_m
        self.navigation.floors.high_floor = self.settings.nav_high_floor
        if self.settings.motion_backend != previous_motion:
            self.motion.classifier = create_motion_classifier(
                self.settings.motion_backend
            )
        if self.settings.ocr_backend != previous_ocr:
            self.text_reader = create_text_reader(self.settings.ocr_backend)
            self.harness.text_reader = self.text_reader
        self.detector.confidence = self.settings.confidence
        if self.settings.describer != previous_describer:
            old_describer = self.describer
            close_describer = getattr(old_describer, "close", None)
            if callable(close_describer):
                try:
                    close_describer()
                except Exception:  # pragma: no cover - worker already gone
                    traceback.print_exc()
            self.describer = create_describer(self.settings.describer)
            self.harness.describer = self.describer
        if self.settings.asr_backend != previous_asr:
            old_asr = self.asr
            close_asr = getattr(old_asr, "close", None)
            if callable(close_asr):
                try:
                    close_asr()
                except Exception:  # pragma: no cover - worker already gone
                    traceback.print_exc()
            self.asr = create_asr(self.settings.asr_backend)
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                pass  # sync caller (tests); the next listen() warms it
            else:
                self._tasks.append(
                    loop.create_task(self._warm_models(greet=False))
                )
        if self.settings.wake_enabled != previous_wake:
            self._wake_stop.set()
            # Re-enabling must reuse the idle loop started at launch; starting
            # another would double-record and answer every phrase twice.
            if (
                self.settings.wake_enabled
                and self.microphone.available()
                and (self._wake_task is None or self._wake_task.done())
            ):
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    pass
                else:
                    self._wake_task = loop.create_task(self._wake_loop())
                    self._tasks.append(self._wake_task)
        if (
            (previous_alerts and not self.settings.alerts_enabled)
            or self.settings.alert_style != previous_style
        ):
            self._silence_soon()
        self._applied = copy.copy(self.settings)
        try:
            self.settings.save()
            self.settings_error = None
        except Exception as exc:
            # A read-only config directory (or a Pyodide virtual FS) used to
            # make Save look like it worked and then silently revert on the
            # next launch. Never let a persistence error escape an event
            # handler; show it in the status card and speak it.
            self.settings_error = f"Could not save settings: {exc}"
            print(f"[settings] {self.settings_error}", flush=True)
        self._notify()
        return self.settings

    def nearest_distance(self) -> float | None:
        """Best current estimate, used by the calibration dialog."""
        if self.scene.hazards:
            return self.scene.hazards[0].distance_m
        for item in self.scene.items:
            if item.distance_m is not None:
                return item.distance_m
        return None

    def snapshot(self) -> dict[str, object]:
        """Small status payload for the UI."""
        nearest = self.scene.hazards[0] if self.scene.hazards else None
        return {
            "status": self.status,
            "answer": self.answer,
            "heard": self.heard,
            "listening": self.listening,
            "speaking": self.speaking,
            "asr": self.asr.name,
            "wake": self.settings.wake_word if self.settings.wake_enabled else "",
            "wake_active": self._wake_task is not None
            and not self._wake_task.done(),
            "alerts_enabled": self.settings.alerts_enabled,
            "hands_free": self.settings.hands_free,
            "settings_error": self.settings_error or "",
            "voice_db": self.last_voice_db,
            "noise_db": self.last_noise_db,
            "voice_distance_m": self.last_voice_distance_m,
            "voice_near": self.last_voice_near,
            "hazards": len(self.scene.hazards),
            "detections": len(self.scene.detections),
            "moving": sum(1 for motion in self.scene.motions if motion.moving),
            "activity": (
                self.scene.activities[0].label if self.scene.activities else ""
            ),
            "nearest": nearest.speech if nearest else "",
            "referent": (self.memory.last().label if self.memory.last() else ""),
            "repair": ", ".join(
                f"{heard}->{fixed}" for heard, fixed in self.last_repairs
            ),
            "harness": self.last_harness.text if self.last_harness else "",
            "harness_confidence": (
                round(self.last_harness.confidence, 2)
                if self.last_harness
                else 0.0
            ),
            "warn": self.settings.alert_near_m,
            "close": self.settings.alert_close_m,
            "fps": self.last_frame.fps if self.last_frame else 0.0,
            "model_error": self.model_error,
        }
