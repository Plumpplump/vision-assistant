# Author: David Li, SISHK

"""User settings: plain data plus JSON persistence, no Flet types."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

try:  # optional: only used to pick a per-user config directory
    from platformdirs import user_config_dir
except ImportError:  # pragma: no cover
    user_config_dir = None  # type: ignore[assignment]

APP_NAME = "vision-assist"
SETTINGS_FILE = "settings.json"
# v2: always-on listening is on by default (the wake phrase is optional via
# hands_free). Older files written while v1 defaulted wake_enabled=False are
# migrated once so the app responds after the greeting.
SETTINGS_VERSION = 2


def default_path() -> Path:
    if user_config_dir is not None:
        return Path(user_config_dir(APP_NAME)) / SETTINGS_FILE
    return Path.home() / f".{APP_NAME}" / SETTINGS_FILE


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class Settings:
    # camera
    camera_index: int = 0
    # detection
    confidence: float = 0.45
    min_size_ratio: float = 0.03
    # camera calibration (metres / degrees)
    camera_height_m: float = 1.1
    camera_pitch_deg: float = 20.0
    camera_hfov_deg: float = 65.0
    # Height of the surface that described objects rest on (0 = floor,
    # 0.75 = a typical desk). Walking hazards always use the floor.
    surface_height_m: float = 0.75
    distance_scale: float = 1.0
    # alerts
    alerts_enabled: bool = False
    # Automatic "vehicle approaching" cue from track kinematics. It is a
    # sub-switch of alerts_enabled, so no sound plays until path alerts are on.
    vehicle_alerts_enabled: bool = True
    # Automatic "a person may have fallen" cue from persistent pose evidence.
    # Also a sub-switch of alerts_enabled.
    fall_alerts_enabled: bool = True
    alert_style: str = "soft"
    alert_volume: float = 0.45
    alert_close_m: float = 0.6
    alert_near_m: float = 1.0
    corridor: float = 0.35
    haptics_enabled: bool = True
    # speech
    # Always-on listening is on by default so the app answers after the
    # greeting; hands_free=True means no wake phrase is required. "wake up
    # off" pauses the always-on loop; Talk, shake and typing always work.
    wake_enabled: bool = True
    wake_word: str = "hey vision"
    # Hands-free: the always-on VAD loop answers a recognised command without
    # the wake phrase. Background chatter that is not a command is ignored.
    hands_free: bool = True
    # Proximity gate for hands-free commands. A loudness/distance estimate
    # rejects voices that are clearly farther away; it is not speaker ID.
    voice_gate_enabled: bool = True
    voice_max_distance_m: float = 1.5
    voice_reference_db: float = -28.0
    voice_reference_distance_m: float = 0.6
    voice_gate_snr_db: float = 6.0
    # True after the first explicit Talk/wake utterance or the Settings
    # calibration button. Until then the -28 dB default is used.
    voice_calibrated: bool = False
    # Silero VAD speech threshold. Lower = more sensitive (better for quiet
    # speakers, more false triggers in a noisy room).
    vad_threshold: float = 0.4
    greet_enabled: bool = True
    greet_name: str = "David"
    follow_up_seconds: float = 6.0
    asr_backend: str = "parakeet"
    # Repair the transit words Parakeet mishears (exit/acid, bus stop/bust stop).
    asr_repair: bool = True
    listen_seconds: float = 8.0
    speech_enabled: bool = True
    speech_volume: float = 1.0
    voice: str = "af_heart"
    speed: float = 1.0
    # navigation
    nav_speed_mps: float = 1.2
    # Demo walker: advance the route from elapsed time. Off by default so a
    # phone uses real footfalls/position; enable it for a laptop demo.
    nav_simulate_walk: bool = False
    nav_floor_height_m: float = 3.0
    nav_high_floor: int = 3
    # Compass: true north = magnetic north + declination + user offset.
    nav_declination_deg: float = -2.5
    nav_heading_offset_deg: float = 0.0
    nav_step_length_m: float = 0.7
    # "auto" uses TinyHAR when its bundle is present, else the rule-based
    # vertical-motion classifier.
    motion_backend: str = "auto"
    # "auto" uses RapidOCR/PP-OCR when installed, else no text reader.
    ocr_backend: str = "auto"
    # accessibility
    ui_scale: float = 1.0
    high_contrast: bool = False
    # model selection
    describer: str = "auto"
    # VLM input budget for object/room descriptions (multiple of 32). 192 is a
    # little sharper than 128 at a small latency cost; sign crops use 224.
    vlm_detail: int = 192
    clip_threshold: float = 0.22
    settings_version: int = SETTINGS_VERSION

    def normalized(self) -> "Settings":
        self.camera_index = int(self.camera_index)
        self.confidence = _clamp(float(self.confidence), 0.05, 0.95)
        self.min_size_ratio = _clamp(float(self.min_size_ratio), 0.005, 0.5)
        self.camera_height_m = _clamp(float(self.camera_height_m), 0.3, 2.0)
        self.camera_pitch_deg = _clamp(float(self.camera_pitch_deg), 0.0, 60.0)
        self.camera_hfov_deg = _clamp(float(self.camera_hfov_deg), 30.0, 120.0)
        self.surface_height_m = _clamp(float(self.surface_height_m), 0.0, 1.5)
        self.distance_scale = _clamp(float(self.distance_scale), 0.1, 10.0)
        self.alert_close_m = _clamp(float(self.alert_close_m), 0.2, 5.0)
        self.alert_near_m = _clamp(float(self.alert_near_m), 0.4, 12.0)
        if self.alert_near_m <= self.alert_close_m:
            self.alert_near_m = self.alert_close_m + 0.5
        self.alert_volume = _clamp(float(self.alert_volume), 0.0, 1.0)
        self.corridor = _clamp(float(self.corridor), 0.1, 1.0)
        self.speech_volume = _clamp(float(self.speech_volume), 0.0, 1.0)
        self.speed = _clamp(float(self.speed), 0.5, 2.0)
        self.vad_threshold = _clamp(float(self.vad_threshold), 0.15, 0.85)
        self.voice_max_distance_m = _clamp(
            float(self.voice_max_distance_m), 0.3, 5.0
        )
        self.voice_reference_db = _clamp(float(self.voice_reference_db), -70.0, -5.0)
        self.voice_reference_distance_m = _clamp(
            float(self.voice_reference_distance_m), 0.2, 2.0
        )
        self.voice_gate_snr_db = _clamp(float(self.voice_gate_snr_db), 0.0, 20.0)
        self.ui_scale = _clamp(float(self.ui_scale), 1.0, 1.8)
        self.listen_seconds = _clamp(float(self.listen_seconds), 1.0, 30.0)
        self.follow_up_seconds = _clamp(float(self.follow_up_seconds), 0.0, 30.0)
        self.clip_threshold = _clamp(float(self.clip_threshold), 0.10, 0.60)
        self.nav_speed_mps = _clamp(float(self.nav_speed_mps), 0.5, 2.0)
        self.nav_floor_height_m = _clamp(float(self.nav_floor_height_m), 2.0, 5.0)
        self.nav_high_floor = int(max(2, min(20, int(self.nav_high_floor))))
        self.nav_declination_deg = _clamp(
            float(self.nav_declination_deg), -180.0, 180.0
        )
        self.nav_heading_offset_deg = _clamp(
            float(self.nav_heading_offset_deg), -180.0, 180.0
        )
        self.nav_step_length_m = _clamp(float(self.nav_step_length_m), 0.4, 1.2)
        self.vlm_detail = int(
            max(96, min(320, round(float(self.vlm_detail) / 32.0) * 32))
        )
        self.settings_version = int(self.settings_version or SETTINGS_VERSION)
        self.wake_word = (self.wake_word or "").strip() or "hey vision"
        self.greet_name = (self.greet_name or "").strip() or "David"
        self.describer = (self.describer or "").strip() or "auto"
        self.asr_backend = (self.asr_backend or "").strip() or "parakeet"
        self.motion_backend = (self.motion_backend or "").strip() or "auto"
        self.ocr_backend = (self.ocr_backend or "").strip() or "auto"
        return self

    def save(self, path: Path | None = None) -> Path:
        target = path or default_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(asdict(self), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        target = path or default_path()
        if not target.is_file():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        if not isinstance(raw, dict):
            return cls()
        known = {field.name for field in fields(cls)}
        defaults = cls()
        raw_version = 0
        try:
            raw_version = int(raw.get("settings_version", 0) or 0)
        except (TypeError, ValueError):
            raw_version = 0
        # A hand-edited or older file can contain a non-numeric value. Coerce
        # what is unambiguous and drop only the fields that cannot be used,
        # rather than refusing to start with a corrupt settings file.
        values: dict[str, object] = {}
        for key, value in raw.items():
            if key not in known:
                continue
            default = getattr(defaults, key)
            try:
                if isinstance(default, bool):
                    if not isinstance(value, bool):
                        raise TypeError(key)
                elif isinstance(default, int):
                    value = int(value)
                elif isinstance(default, float):
                    value = float(value)
                elif isinstance(default, str) and not isinstance(value, str):
                    raise TypeError(key)
            except (TypeError, ValueError):
                continue
            values[key] = value
        if raw_version < SETTINGS_VERSION:
            # One-time migration from the version that started silent by
            # default: turn always-on listening back on so questions after the
            # greeting are answered. Users can still say "wake up off".
            values["wake_enabled"] = defaults.wake_enabled
            values["settings_version"] = SETTINGS_VERSION
        try:
            return cls(**values).normalized()
        except (TypeError, ValueError):
            return cls()
