# Author: David Li, SISHK

"""Flet UI: AppBar, camera preview, status panel, settings dialog.

The UI is deliberately thin: it owns Flet controls and a preview loop, while
:class:`app.assistant.Assistant` owns the camera, models and state.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import os
import time
import traceback

import flet as ft

from adapters.capture import FletCameraSource
from adapters.detection.preview import annotate_jpeg
from adapters.models import available_backends
from adapters.paths import model_path
from adapters.speech import (
    DEFAULT_VOICE,
    FletAudioRecorderMicrophone,
    ParadeeTts,
    TtsError,
)
from app.assistant import SAFETY_TEXT, Assistant
from domain import AlertStyle, Settings, calibrate_scale

from .audio import FletSpeaker

PREVIEW_INTERVAL = 0.08
CARD_RADIUS = 14
PANEL_WIDTH = 380

# 1x1 transparent PNG: ft.Image requires a src, and an empty one is rejected.
BLANK_PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/wIAAgMBAp0Y"
    "VwAAAABJRU5ErkJggg=="
)


def preview_enabled_by_default() -> bool:
    """Whether to stream annotated camera frames to the Flet client.

    This is an opt-out switch, not a platform default: the preview is a
    sighted-helper feature, and a client that cannot render the image updates
    can run with ``VISIONASSIST_PREVIEW=0``.
    """
    override = os.getenv("VISIONASSIST_PREVIEW")
    if override is None:
        return True
    return override.strip().lower() not in {"0", "false", "off", "no"}


class VisionAssistApp:
    def __init__(self, page: ft.Page, settings: Settings | None = None) -> None:
        self.page = page
        self.settings = settings or Settings.load()
        self.tts = ParadeeTts()
        self.speaker = FletSpeaker(page, self.tts)
        self.microphone = FletAudioRecorderMicrophone(page)
        self.native_camera = None
        source = None
        if self._use_flet_camera(page):
            try:
                import flet_camera as fc
            except Exception:  # pragma: no cover - extension missing
                fc = None
            if fc is not None:
                self.native_camera = fc.Camera(preview_enabled=True)
                source = FletCameraSource(page, self.native_camera)
        self.assistant = Assistant(
            speaker=self.speaker,
            settings=self.settings,
            tts=self.tts,
            microphone=self.microphone,
            source=source,
        )
        self._last_frame = None
        self._last_snapshot: dict[str, object] = {}
        self._closed = False
        self.preview_enabled = preview_enabled_by_default()
        self.shake = None
        self.barometer = None
        self.accelerometer = None
        self.gyroscope = None
        self.magnetometer = None
        self._accel: tuple[float, float, float] | None = None
        self._mag: tuple[float, float, float] | None = None
        self._gyro: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_altitude_m: float | None = None
        # IMU samples are collected on the event loop and classified off it.
        self._motion_samples: list[tuple[float, ...]] = []
        self._settings_open = False
        self._settings_dialog: ft.AlertDialog | None = None
        # The dialog applies geometry/preset/calibration changes live. Keep the
        # settings from the moment it opened so Cancel can put them back.
        self._settings_snapshot: Settings | None = None
        self._settings_saved = False
        # Accessibility values that were used to build the current page; a
        # change means the whole layout must be rebuilt, not just repainted.
        self._ui_scale = self.settings.ui_scale
        self._high_contrast = self.settings.high_contrast

        self._build_controls()
        self._build_layout()
        self.assistant.add_listener(self._refresh_status)

    # ------------------------------------------------------------------ layout

    def _sz(self, size: float) -> float:
        """Font size with the user's accessibility scale applied."""
        return round(float(size) * max(1.0, float(self.settings.ui_scale)), 1)

    def _muted(self, color: str) -> str:
        """Secondary text colour; black when high contrast is requested."""
        return ft.Colors.BLACK if self.settings.high_contrast else color

    def _build_controls(self) -> None:
        self.preview_image = ft.Image(
            key="preview",
            src=BLANK_PIXEL,
            fit=ft.BoxFit.CONTAIN,
            expand=True,
            visible=False,
            # Without this Flutter shows nothing for a frame each time the
            # provider changes -> a visible flash at camera frame rate.
            gapless_playback=True,
        )
        self.placeholder_text = ft.Text(
            "Starting camera…",
            size=self._sz(16),
            color=ft.Colors.BLUE_GREY_100,
            text_align=ft.TextAlign.CENTER,
        )
        self.placeholder = ft.Container(
            key="preview_placeholder",
            expand=True,
            alignment=ft.Alignment.CENTER,
            padding=24,
            content=ft.Column(
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                alignment=ft.MainAxisAlignment.CENTER,
                controls=[
                    ft.Icon(ft.Icons.VISIBILITY, size=48, color=ft.Colors.BLUE_GREY_200),
                    self.placeholder_text,
                ],
            ),
        )
        self.preview = ft.Container(
            key="preview_card",
            expand=3,
            bgcolor=ft.Colors.BLACK,
            border_radius=CARD_RADIUS,
            content=ft.Stack(
                # EXPAND + Image(fit=CONTAIN) keeps the frame centred with equal
                # letterbox bars instead of pinning it to the top-left corner.
                fit=ft.StackFit.EXPAND,
                controls=[
                    self.placeholder,
                    *(
                        [self.native_camera]
                        if getattr(self, "native_camera", None) is not None
                        else []
                    ),
                    self.preview_image,
                ],
            ),
        )

        self.status_text = ft.Text(
            "starting",
            key="status",
            size=self._sz(14),
            color=self._muted(ft.Colors.BLUE_GREY_700),
        )
        self.camera_text = ft.Text(
            "camera —",
            key="camera",
            size=self._sz(13),
            color=self._muted(ft.Colors.BLUE_GREY_600),
        )
        self.detection_text = ft.Text(
            "0 objects",
            key="detections",
            size=self._sz(13),
            color=self._muted(ft.Colors.BLUE_GREY_600),
        )
        self.mode_text = ft.Text(
            "Ready",
            key="mode",
            size=self._sz(19),
            weight=ft.FontWeight.W_700,
            color=ft.Colors.BLUE_GREY_900 if not self.settings.high_contrast else ft.Colors.BLACK,
        )
        self.hazard_text = ft.Text(
            "path clear",
            key="hazard",
            size=self._sz(16),
            weight=ft.FontWeight.W_700,
            color=ft.Colors.GREEN_800
            if self.settings.high_contrast
            else ft.Colors.GREEN_700,
        )
        self.model_text = ft.Text(
            "",
            key="model",
            size=self._sz(12),
            color=self._muted(ft.Colors.BLUE_GREY_500),
        )
        self.settings_error_text = ft.Text(
            "",
            key="settings_error",
            size=self._sz(13),
            color=ft.Colors.RED_900,
            visible=False,
        )
        self.heard_text = ft.Text(
            "Heard: —",
            key="heard",
            size=self._sz(14),
            color=self._muted(ft.Colors.BLUE_GREY_700),
        )
        self.voice_level_text = ft.Text(
            "Voice level: speak to measure",
            key="voice_level",
            size=self._sz(13),
            color=self._muted(ft.Colors.BLUE_GREY_600),
        )
        self.answer_text = ft.Text(
            "Ask me what is in front of you.",
            key="answer",
            size=self._sz(22),
            selectable=True,
            weight=ft.FontWeight.W_600,
            color=ft.Colors.BLACK
            if self.settings.high_contrast
            else ft.Colors.BLUE_GREY_900,
        )

        self.command = ft.TextField(
            key="command",
            hint_text="Type a command: what is in front of me?",
            expand=True,
            on_submit=self._on_send,
            dense=True,
        )
        self.send_button = ft.IconButton(
            key="send",
            icon=ft.Icons.SEND,
            icon_size=self._sz(22),
            tooltip="Send command",
            on_click=self._on_send,
        )
        self.talk_button = ft.FilledButton(
            key="talk",
            content="Talk",
            icon=ft.Icons.MIC,
            height=self._sz(50),
            style=ft.ButtonStyle(text_style=ft.TextStyle(size=self._sz(16))),
            on_click=self._on_talk,
            tooltip="Tap once, speak, then pause (or shake the phone)",
        )
        self.scene_button = ft.FilledButton(
            key="ask_scene",
            content="What's in front?",
            icon=ft.Icons.HEARING,
            height=self._sz(44),
            style=ft.ButtonStyle(text_style=ft.TextStyle(size=self._sz(14))),
            on_click=self._ask_scene,
            tooltip="Describe what is in front of you",
        )
        self.describe_button = ft.OutlinedButton(
            key="ask_describe",
            content="Describe it",
            icon=ft.Icons.SEARCH,
            height=self._sz(44),
            style=ft.ButtonStyle(text_style=ft.TextStyle(size=self._sz(14))),
            on_click=self._ask_describe,
            tooltip="Describe the largest object in front of you",
        )
        self.stop_button = ft.OutlinedButton(
            key="ask_stop",
            content="Stop",
            icon=ft.Icons.STOP,
            height=self._sz(44),
            style=ft.ButtonStyle(text_style=ft.TextStyle(size=self._sz(14))),
            on_click=self._ask_stop,
            tooltip="Stop talking and searching",
        )
        self.sign_button = ft.OutlinedButton(
            key="ask_sign",
            content="Read sign",
            icon=ft.Icons.SIGNPOST,
            height=self._sz(44),
            style=ft.ButtonStyle(text_style=ft.TextStyle(size=self._sz(14))),
            on_click=self._ask_sign,
            tooltip="Read the sign in front of you",
        )
        self.bus_button = ft.OutlinedButton(
            key="ask_bus",
            content="Bus stop?",
            icon=ft.Icons.DIRECTIONS_BUS,
            height=self._sz(44),
            style=ft.ButtonStyle(text_style=ft.TextStyle(size=self._sz(14))),
            on_click=self._ask_bus,
            tooltip="Check whether this is a bus stop",
        )
        self.exit_button = ft.OutlinedButton(
            key="ask_exit",
            content="Where's the exit?",
            icon=ft.Icons.EXIT_TO_APP,
            height=self._sz(44),
            style=ft.ButtonStyle(text_style=ft.TextStyle(size=self._sz(14))),
            on_click=self._ask_exit,
            tooltip="Find the nearest exit sign",
        )

        self.mute_button = ft.IconButton(
            key="mute",
            icon=ft.Icons.VOLUME_UP if self.settings.alerts_enabled else ft.Icons.VOLUME_OFF,
            icon_size=self._sz(24),
            tooltip="Mute / unmute path alerts",
            on_click=self._toggle_mute,
        )
        self.settings_button = ft.IconButton(
            key="settings",
            icon=ft.Icons.SETTINGS,
            icon_size=self._sz(24),
            tooltip="Settings",
            on_click=self._open_settings,
        )

    def _sidebar(self) -> ft.Control:
        self.hint_text = ft.Text(
            "",
            size=self._sz(12),
            color=self._muted(ft.Colors.BLUE_GREY_500),
        )
        return ft.Container(
            width=int(PANEL_WIDTH * min(max(1.0, self.settings.ui_scale), 1.5)),
            content=ft.Column(
                spacing=12,
                scroll=ft.ScrollMode.AUTO,
                controls=[
                    self._card(
                        "Status",
                        [
                            self.mode_text,
                            self.status_text,
                            ft.Row([self.camera_text, self.detection_text], spacing=16),
                            self.hazard_text,
                            self.heard_text,
                            self.voice_level_text,
                            self.settings_error_text,
                            self.model_text,
                        ],
                    ),
                    self._card(
                        "Last answer",
                        [self.answer_text],
                    ),
                    self._card(
                        "Ask",
                        [
                            self.talk_button,
                            ft.Row([self.command, self.send_button], spacing=4),
                            ft.Row(
                                [self.scene_button, self.describe_button, self.stop_button],
                                wrap=True,
                                spacing=8,
                            ),
                            ft.Row(
                                [self.sign_button, self.bus_button, self.exit_button],
                                wrap=True,
                                spacing=8,
                            ),
                            self.hint_text,
                        ],
                    ),
                    self._card("Alert legend", [self._legend()]),
                ],
            ),
        )

    def _legend(self) -> ft.Control:
        def dot(color: str, text: str) -> ft.Control:
            return ft.Row(
                spacing=8,
                controls=[
                    ft.Container(width=14, height=14, bgcolor=color, border_radius=7),
                    ft.Text(
                        text,
                        size=self._sz(13),
                        color=self._muted(ft.Colors.BLUE_GREY_800),
                    ),
                ],
            )

        close = float(self.settings.alert_close_m)
        near = float(self.settings.alert_near_m)
        status = (
            []
            if self.settings.alerts_enabled
            else [
                ft.Text(
                    "Path alerts are off. Use the speaker button in the "
                    "title bar or Settings to turn them on.",
                    size=self._sz(13),
                    weight=ft.FontWeight.W_700,
                    color=self._muted(ft.Colors.BLUE_GREY_700),
                )
            ]
        )
        return ft.Column(
            spacing=6,
            controls=[
                *status,
                dot(
                    ft.Colors.RED_500,
                    f"under {close:.1f} m — quick chime + haptic",
                ),
                dot(
                    ft.Colors.AMBER_600,
                    f"{close:.1f}–{near:.1f} m — one quiet chime",
                ),
                dot(ft.Colors.GREEN_500, f"beyond {near:.1f} m — silent"),
                ft.Text(
                    "Distances come from camera height and tilt — adjust both "
                    "in Settings until the metre readout matches your floor. "
                    "Quiet by default; short ticks, haptics or a spoken "
                    "\"Careful\" are available instead.",
                    size=self._sz(12),
                    color=self._muted(ft.Colors.BLUE_GREY_500),
                ),
                ft.Text(
                    SAFETY_TEXT + " Keep using your primary mobility aid.",
                    size=self._sz(13),
                    weight=ft.FontWeight.W_700,
                    color=ft.Colors.RED_900,
                ),
            ],
        )

    def _card(self, title: str, controls: list[ft.Control]) -> ft.Control:
        return ft.Container(
            padding=14,
            border_radius=CARD_RADIUS,
            bgcolor=ft.Colors.WHITE,
            border=(
                ft.Border.all(2, ft.Colors.BLACK)
                if self.settings.high_contrast
                else ft.Border.all(1, ft.Colors.BLUE_GREY_100)
            ),
            content=ft.Column(
                spacing=8,
                controls=[
                    ft.Text(
                        title.upper(),
                        size=self._sz(12),
                        weight=ft.FontWeight.W_700,
                        color=self._muted(ft.Colors.BLUE_GREY_500),
                    ),
                    *controls,
                ],
            ),
        )

    def _build_layout(self) -> None:
        page = self.page
        page.title = "VisionAssist"
        page.theme_mode = ft.ThemeMode.LIGHT
        page.padding = 0
        page.bgcolor = (
            ft.Colors.WHITE if self.settings.high_contrast else ft.Colors.BLUE_GREY_50
        )
        page.window.width = 1180
        page.window.height = 840
        page.window.min_width = 720
        page.window.min_height = 560
        page.appbar = ft.AppBar(
            title=ft.Row(
                spacing=10,
                controls=[
                    ft.Icon(
                        ft.Icons.ACCESSIBILITY_NEW,
                        color=ft.Colors.BLACK
                        if self.settings.high_contrast
                        else ft.Colors.BLUE_GREY_900,
                    ),
                    ft.Text(
                        "VisionAssist",
                        size=self._sz(21),
                        weight=ft.FontWeight.W_700,
                        color=ft.Colors.BLACK
                        if self.settings.high_contrast
                        else ft.Colors.BLUE_GREY_900,
                    ),
                ],
            ),
            bgcolor=ft.Colors.WHITE,
            color=ft.Colors.BLACK
            if self.settings.high_contrast
            else ft.Colors.BLUE_GREY_900,
            elevation=1,
            actions=[
                ft.Semantics(
                    content=self.mute_button,
                    button=True,
                    label="Mute or unmute path alerts",
                ),
                ft.Semantics(
                    content=self.settings_button,
                    button=True,
                    label="Settings",
                ),
            ],
        )
        page.add(
            ft.SafeArea(
                expand=True,
                content=ft.Container(
                    padding=16,
                    bgcolor=(
                        ft.Colors.WHITE
                        if self.settings.high_contrast
                        else ft.Colors.BLUE_GREY_50
                    ),
                    content=ft.Row(
                        expand=True,
                        spacing=16,
                        controls=[self.preview, self._sidebar()],
                    ),
                ),
            )
        )

    # ---------------------------------------------------------------- lifecycle

    def _rebuild_ui(self) -> None:
        """Rebuild after a text-size/contrast change; sizes are baked in."""
        self._ui_scale = self.settings.ui_scale
        self._high_contrast = self.settings.high_contrast
        self._last_frame = None
        self._last_snapshot = {}
        self.page.controls.clear()
        self._build_controls()
        self._build_layout()
        self._refresh_status()
        self.page.update()

    @staticmethod
    def _shake_supported(page: ft.Page) -> bool:
        """ShakeDetector only exists on Android, iOS and the web client."""
        if bool(getattr(page, "web", False)):
            return True
        platform = getattr(page, "platform", None)
        check = getattr(platform, "is_mobile", None)
        return bool(check()) if callable(check) else False

    @staticmethod
    def _use_flet_camera(page: ft.Page) -> bool:
        """Use the platform camera plugin on Android/iOS, not OpenCV."""
        if bool(getattr(page, "web", False)):
            return False
        return getattr(page, "platform", None) in {
            ft.PagePlatform.ANDROID,
            ft.PagePlatform.IOS,
        }

    def mount(self) -> None:
        self.page.on_disconnect = self._on_disconnect
        self.page.on_error = self._on_page_error
        self.page.on_close = self._on_page_close
        # Hands-free fallback for phone use: shake instead of finding a button.
        # ShakeDetector raises during construction on desktop, so create it only
        # where the service exists. Talk, typed commands and wake still work.
        self.shake = None
        if self._shake_supported(self.page):
            self.shake = ft.ShakeDetector(on_shake=self._on_shake)
            self.page.services.append(self.shake)
            self.page.update()
        # Floor context for route advice. The barometer is mobile/web only;
        # desktop keeps the last floor unknown, so the app says nothing rather
        # than guessing. The first street-level reading becomes the baseline.
        self.barometer = None
        if self._shake_supported(self.page):
            try:
                self.barometer = ft.Barometer(interval=ft.Duration(seconds=2))
                self.barometer.on_reading = self._on_barometer
                self.page.services.append(self.barometer)
                self.page.update()
            except Exception:
                self.barometer = None
        # IMU for the TinyHAR/rule vertical-motion pipeline. 20 ms is 50 Hz;
        # the window buffer decides when a prediction is due, so a slower
        # device simply emits fewer samples.
        self.accelerometer = None
        self.gyroscope = None
        if self._shake_supported(self.page):
            try:
                self.accelerometer = ft.Accelerometer(
                    interval=ft.Duration(milliseconds=20),
                    on_reading=self._on_accelerometer,
                )
                self.page.services.append(self.accelerometer)
            except Exception:
                self.accelerometer = None
            try:
                self.gyroscope = ft.Gyroscope(
                    interval=ft.Duration(milliseconds=20),
                    on_reading=self._on_gyroscope,
                )
                self.page.services.append(self.gyroscope)
            except Exception:
                self.gyroscope = None
            try:
                self.magnetometer = ft.Magnetometer(
                    interval=ft.Duration(milliseconds=100),
                    on_reading=self._on_magnetometer,
                )
                self.page.services.append(self.magnetometer)
            except Exception:
                self.magnetometer = None
            self.page.update()
        self.page.run_task(self.assistant.start)
        self.page.run_task(self._preview_loop)
        self.page.run_task(self._motion_loop)

    def _on_disconnect(self, event: object) -> None:
        print("[ui] client disconnected", flush=True)
        self._closed = True
        try:
            # Cancel the perception/wake tasks and close the microphone too;
            # otherwise a web/multi-session client keeps recording after the
            # page is gone. ``shutdown`` is idempotent.
            self.page.run_task(self.assistant.shutdown)
        except Exception:  # pragma: no cover - shutdown must never raise
            try:
                self.assistant.source.stop()
            except Exception:
                pass

    def _on_page_error(self, event: object) -> None:
        """Log a client-side error instead of silently showing a loading screen."""
        data = getattr(event, "data", event)
        print(f"[ui] page error: {data}", flush=True)

    def _on_page_close(self, event: object) -> None:
        print("[ui] page closed", flush=True)

    async def _preview_loop(self) -> None:
        if getattr(self, "native_camera", None) is not None:
            # The platform camera control renders its own live preview. Keep
            # the annotated ft.Image out of the way and only refresh status.
            self.preview_image.visible = False
            while not self._closed:
                if not self._settings_open:
                    self._refresh_status()
                await asyncio.sleep(0.2)
            return
        if not getattr(self, "preview_enabled", True):
            self.placeholder_text.value = (
                "Preview is off. Set VISIONASSIST_PREVIEW=1 to stream it."
            )
            self.preview_image.visible = False
            self.placeholder.visible = True
            while not self._closed:
                if not self._settings_open:
                    self._refresh_status()
                await asyncio.sleep(0.5)
            return
        while not self._closed:
            if self._settings_open:
                # Keep capturing (the assistant owns the camera) but do not
                # push page patches over the settings dialog.
                await asyncio.sleep(PREVIEW_INTERVAL)
                continue
            frame = self.assistant.source.latest()
            if (
                frame is not None
                and frame.image is not None
                and frame is not self._last_frame
            ):
                self._last_frame = frame
                try:
                    jpeg = await asyncio.to_thread(
                        annotate_jpeg, frame.image, self.assistant.scene
                    )
                except Exception:  # pragma: no cover - drawing must never kill the UI
                    traceback.print_exc()
                    jpeg = b""
                if jpeg:
                    self.preview_image.src = jpeg
                    self.preview_image.visible = True
                    self.placeholder.visible = False
                self._refresh_status()
                try:
                    self.page.update()
                except RuntimeError:  # session torn down while the window closed
                    self._closed = True
                    break
            await asyncio.sleep(PREVIEW_INTERVAL)

    # ------------------------------------------------------------------ status

    def _refresh_status(self) -> None:
        if self._settings_open:
            return
        snapshot = self.assistant.snapshot()
        if snapshot == self._last_snapshot:
            return
        self._last_snapshot = snapshot

        self.status_text.value = str(snapshot["status"])
        nearest = str(snapshot["nearest"])
        self.hazard_text.value = nearest or "path clear"
        if self.settings.high_contrast:
            self.hazard_text.color = (
                ft.Colors.RED_900
                if "close" in nearest
                else ft.Colors.ORANGE_900
                if nearest
                else ft.Colors.GREEN_900
            )
        else:
            self.hazard_text.color = (
                ft.Colors.RED_600
                if "close" in nearest
                else ft.Colors.AMBER_700
                if nearest
                else ft.Colors.GREEN_700
            )
        self.detection_text.value = (
            f"{snapshot['detections']} objects · {snapshot.get('moving', 0)} moving"
        )
        fps = float(snapshot["fps"] or 0.0)
        source = self.assistant.source
        self.camera_text.value = f"{source.name} · {fps:.1f} fps"
        self.answer_text.value = str(snapshot["answer"] or "Ask me what is in front of you.")
        self.mute_button.icon = (
            ft.Icons.VOLUME_UP
            if snapshot.get("alerts_enabled")
            else ft.Icons.VOLUME_OFF
        )
        heard = str(snapshot.get("heard") or "")
        repair = str(snapshot.get("repair") or "")
        if heard and repair:
            self.heard_text.value = f"Heard: {heard} (corrected {repair})"
        else:
            self.heard_text.value = f"Heard: {heard}" if heard else "Heard: —"
        voice_db = snapshot.get("voice_db")
        noise_db = snapshot.get("noise_db")
        if voice_db is None:
            self.voice_level_text.value = "Voice level: speak to measure"
            self.voice_level_text.color = self._muted(ft.Colors.BLUE_GREY_600)
        else:
            distance = snapshot.get("voice_distance_m")
            near = bool(snapshot.get("voice_near", True))
            suffix = (
                "gate off"
                if not self.assistant.settings.voice_gate_enabled
                else "nearby"
                if near
                else "too far/quiet for hands-free"
            )
            if distance is not None:
                suffix += f", ~{float(distance):.1f} m"
            room = (
                f" · room {float(noise_db):.0f} dB"
                if noise_db is not None
                else ""
            )
            self.voice_level_text.value = (
                f"Voice {float(voice_db):.0f} dB{room} · {suffix}"
            )
            if near:
                self.voice_level_text.color = (
                    ft.Colors.GREEN_900
                    if self.settings.high_contrast
                    else ft.Colors.GREEN_700
                )
            else:
                self.voice_level_text.color = (
                    ft.Colors.ORANGE_900
                    if self.settings.high_contrast
                    else ft.Colors.AMBER_800
                )
        listening = bool(snapshot.get("listening"))
        self.talk_button.content = "Listening… tap to stop" if listening else "Talk"
        self.talk_button.icon = ft.Icons.STOP if listening else ft.Icons.MIC

        wake_word = str(snapshot.get("wake") or "")
        wake_active = bool(snapshot.get("wake_active"))
        hands_free = bool(snapshot.get("hands_free"))
        speaking = bool(snapshot.get("speaking"))
        self.mode_text.value = (
            "Listening now — speak"
            if listening
            else "Answering — tap Stop to interrupt"
            if speaking
            else "Listening hands-free — just ask"
            if wake_active and hands_free
            else f"Say “{wake_word}”"
            if wake_active
            else "Tap Talk or type"
        )
        self.mode_text.color = (
            ft.Colors.BLACK
            if self.settings.high_contrast
            else ft.Colors.BLUE_GREY_900
        )
        if wake_active and hands_free:
            self.hint_text.value = (
                f"Hands-free is on: just ask a question. Try “what does the "
                f"sign say”, “is this a bus stop” or “where is exit B”. You can "
                f"also say “{wake_word}”. Tap Talk, shake the phone, or type as "
                "a fallback. Recording stops when you pause."
            )
        elif wake_active:
            self.hint_text.value = (
                f"Say “{wake_word}” to start, or tap Talk and speak. Ask about "
                "a sign, a bus stop or an exit. Recording stops when you pause. "
                "Typing is the fallback without a microphone."
            )
        else:
            self.hint_text.value = (
                "Always-listen is off. Tap Talk, shake the phone, or type a "
                "command."
            )
        error = str(snapshot.get("settings_error") or "")
        self.settings_error_text.value = error
        self.settings_error_text.visible = bool(error)

        parts = [f"detector: {self.assistant.detector.name}"]
        parts.append(f"describer: {self.assistant.describer.name}")
        parts.append(f"asr: {self.assistant.asr.name}")
        parts.append(f"clip: {'on' if self.assistant.clip.available() else 'missing'}")
        parts.append(f"mic: {self.assistant.microphone.name}")
        parts.append(f"warn ≤{float(snapshot.get('warn', 1.0)):.1f} m")
        parts.append(f"dist ×{self.assistant.settings.distance_scale:.2f}")
        parts.append(f"fov {self.assistant.settings.camera_hfov_deg:.0f}°")
        if self.assistant.settings.surface_height_m > 0:
            parts.append(f"surface {self.assistant.settings.surface_height_m:.2f} m")
        if wake_active:
            parts.append(
                "hands-free" if hands_free else f"wake: \"{wake_word}\""
            )
        else:
            parts.append("always-listen: off")
        if self.tts.error is None:
            parts.append("voice: paradee")
        else:
            parts.append("voice: unavailable")
        if source.error:
            parts.append(source.error)
            self.placeholder_text.value = source.error
        elif snapshot["model_error"]:
            parts.append(str(snapshot["model_error"]))
        self.model_text.value = " · ".join(parts)
        try:
            self.page.update()
        except Exception:  # pragma: no cover - page already closed
            pass

    # ----------------------------------------------------------------- actions

    async def _on_talk(self, event: ft.Event[ft.Control]) -> None:
        await self.assistant.listen()

    async def _on_shake(self, event: ft.Event[ft.Control]) -> None:
        if not self.assistant.listening:
            await self.assistant.listen()

    def _on_barometer(self, event: ft.BarometerReadingEvent) -> None:
        try:
            pressure = float(event.pressure)
        except (AttributeError, TypeError, ValueError):
            return
        state = self.assistant.set_pressure(pressure)
        self._last_altitude_m = state.altitude_m

    def _on_accelerometer(self, event: ft.AccelerometerReadingEvent) -> None:
        try:
            self._accel = (float(event.x), float(event.y), float(event.z))
        except (AttributeError, TypeError, ValueError):
            return
        if self._mag is not None:
            mx, my, mz = self._mag
            self.assistant.add_magnetometer(
                mx, my, mz, self._accel[0], self._accel[1], self._accel[2]
            )
        gx, gy, gz = self._gyro
        # Collect only; _motion_loop classifies in a worker thread so ONNX
        # never runs on the Flet event loop.
        self._motion_samples.append(
            (
                self._accel[0],
                self._accel[1],
                self._accel[2],
                gx,
                gy,
                gz,
                self._last_altitude_m
                if self._last_altitude_m is not None
                else 0.0,
                time.monotonic(),
            )
        )
        if len(self._motion_samples) > 500:
            del self._motion_samples[:-500]

    def _on_gyroscope(self, event: ft.GyroscopeReadingEvent) -> None:
        try:
            self._gyro = (float(event.x), float(event.y), float(event.z))
        except (AttributeError, TypeError, ValueError):
            return

    def _on_magnetometer(self, event: ft.MagnetometerReadingEvent) -> None:
        try:
            self._mag = (float(event.x), float(event.y), float(event.z))
        except (AttributeError, TypeError, ValueError):
            return

    async def _motion_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(0.5)
            if not self._motion_samples:
                continue
            samples = self._motion_samples
            self._motion_samples = []
            try:
                _prediction, steps = await asyncio.to_thread(
                    self.assistant.process_motion_samples, samples
                )
                if steps and not self.assistant.settings.nav_simulate_walk:
                    self.assistant.advance_steps(steps)
            except Exception:
                traceback.print_exc()

    async def _ask_scene(self, event: ft.Event[ft.Control]) -> None:
        await self.assistant.ask("what is in front of me")

    async def _ask_describe(self, event: ft.Event[ft.Control]) -> None:
        await self.assistant.ask("describe it")

    async def _ask_sign(self, event: ft.Event[ft.Control]) -> None:
        await self.assistant.ask("what does the sign say")

    async def _ask_bus(self, event: ft.Event[ft.Control]) -> None:
        await self.assistant.ask("is this a bus stop")

    async def _ask_exit(self, event: ft.Event[ft.Control]) -> None:
        await self.assistant.ask("where is the exit")

    async def _ask_stop(self, event: ft.Event[ft.Control]) -> None:
        self.stop_button.content = "Stopped"
        self.page.update()
        await self.assistant.ask("stop")
        await asyncio.sleep(1.0)
        self.stop_button.content = "Stop"
        self.page.update()

    async def _on_send(self, event: ft.Event[ft.Control]) -> None:
        text = (self.command.value or "").strip()
        if not text:
            return
        self.command.value = ""
        self.page.update()
        await self.assistant.ask(text)

    def _toggle_mute(self, event: ft.Event[ft.Control]) -> None:
        self.settings.alerts_enabled = not self.settings.alerts_enabled
        self.assistant.apply_settings(self.settings)
        self.mute_button.icon = (
            ft.Icons.VOLUME_UP if self.settings.alerts_enabled else ft.Icons.VOLUME_OFF
        )
        self.page.update()

    # ----------------------------------------------------------------- settings

    def _voice_options(self) -> list[ft.DropdownOption]:
        try:
            voices = self.tts.voices
        except TtsError:
            voices = {}
        if not voices:
            voices = {DEFAULT_VOICE: "Heart - American, female"}
        return [
            ft.DropdownOption(key=key, text=label) for key, label in voices.items()
        ]

    def _open_settings(self, event: ft.Event[ft.Control]) -> None:
        if self._settings_open:
            return
        # The perception loop refreshes the page at camera rate. Stop those
        # patches while the dialog is open so a slider/switch cannot be
        # overwritten by a stale server-side value mid-edit.
        self._settings_snapshot = copy.deepcopy(self.settings)
        self._settings_saved = False
        dialog = self._build_settings_dialog()
        self._settings_dialog = dialog
        self._settings_open = True
        self.assistant.pause_wake()
        try:
            self.page.show_dialog(dialog)
        except Exception:
            self._settings_open = False
            self._settings_dialog = None
            self._settings_snapshot = None
            self.assistant.resume_wake()
            raise

    def _close_settings_dialog(self) -> None:
        """Close only the settings dialog, never a SnackBar above it."""
        self.assistant.resume_wake()
        dialog = getattr(self, "_settings_dialog", None)
        if dialog is None:
            self.page.pop_dialog()
            return
        dialog.open = False
        dialog.update()
        self._settings_dialog = None

    def _restore_settings_snapshot(self) -> None:
        """Undo live-applied changes when the dialog is cancelled."""
        snapshot = getattr(self, "_settings_snapshot", None)
        if snapshot is None:
            return
        self.settings = self.assistant.apply_settings(snapshot)
        self._settings_snapshot = None

    def _mark_settings_closed(self, event: object = None) -> None:
        if not getattr(self, "_settings_saved", False):
            self._restore_settings_snapshot()
        self._settings_open = False
        self._settings_dialog = None
        self.assistant.resume_wake()
        if (
            self.settings.ui_scale != self._ui_scale
            or self.settings.high_contrast != self._high_contrast
        ):
            self._rebuild_ui()
            return
        self._refresh_status()
        try:
            self.page.update()
        except Exception:  # pragma: no cover - page already gone
            pass

    def _cancel_settings(self, event: ft.Event[ft.Control]) -> None:
        self._close_settings_dialog()
        self._mark_settings_closed()

    def _build_settings_dialog(self) -> ft.AlertDialog:
        """Constructed separately so tests can validate it without a page."""
        settings = self.settings

        def sw(key: str, label: str, value: bool) -> ft.Switch:
            return ft.Switch(
                key=key,
                label=label,
                value=value,
                label_text_style=ft.TextStyle(size=self._sz(14)),
            )

        confidence = ft.Slider(
            key="set_confidence",
            min=0.10,
            max=0.90,
            divisions=16,
            value=settings.confidence,
            label="{value}",
        )
        min_size = ft.Slider(
            key="set_min_size",
            min=0.01,
            max=0.30,
            divisions=29,
            value=settings.min_size_ratio,
            label="{value}",
        )
        ui_scale = ft.Slider(
            key="set_ui_scale",
            min=1.0,
            max=1.8,
            divisions=8,
            value=settings.ui_scale,
            label="{value}×",
        )
        high_contrast = sw(
            "set_high_contrast", "High contrast", settings.high_contrast
        )
        camera_height = ft.Slider(
            key="set_camera_height",
            min=0.4,
            max=1.8,
            divisions=28,
            value=settings.camera_height_m,
            label="{value} m",
        )
        camera_pitch = ft.Slider(
            key="set_camera_pitch",
            min=0.0,
            max=45.0,
            divisions=45,
            value=settings.camera_pitch_deg,
            label="{value}°",
        )
        camera_hfov = ft.Slider(
            key="set_camera_hfov",
            min=40.0,
            max=100.0,
            divisions=60,
            value=settings.camera_hfov_deg,
            label="{value}°",
        )
        surface_height = ft.Slider(
            key="set_surface_height",
            min=0.0,
            max=1.2,
            divisions=24,
            value=settings.surface_height_m,
            label="{value} m",
        )
        alert_near = ft.Slider(
            key="set_alert_near",
            min=0.5,
            max=6.0,
            divisions=55,
            value=settings.alert_near_m,
            label="{value} m",
        )
        alert_close = ft.Slider(
            key="set_alert_close",
            min=0.2,
            max=3.0,
            divisions=28,
            value=settings.alert_close_m,
            label="{value} m",
        )
        def preset_laptop(event: ft.Event[ft.Control]) -> None:
            settings.camera_height_m = 1.1
            settings.surface_height_m = 0.75
            settings.distance_scale = 1.0
            camera_height.value = 1.1
            surface_height.value = 0.75
            distance_scale.value = 1.0
            self.settings = self.assistant.apply_settings(settings)
            estimate_text.value = "Laptop preset: 1.1 m camera, 0.75 m desk."
            self.page.update()

        def preset_wearable(event: ft.Event[ft.Control]) -> None:
            settings.camera_height_m = 1.0
            settings.surface_height_m = 0.0
            settings.distance_scale = 1.0
            camera_height.value = 1.0
            surface_height.value = 0.0
            distance_scale.value = 1.0
            self.settings = self.assistant.apply_settings(settings)
            estimate_text.value = "Wearable preset: floor geometry, scale 1.0."
            self.page.update()

        def apply_distance_settings(event: ft.Event[ft.Control]) -> None:
            """Live-apply the geometry sliders; no Save required."""
            settings.camera_height_m = float(camera_height.value or settings.camera_height_m)
            settings.camera_pitch_deg = float(camera_pitch.value or settings.camera_pitch_deg)
            settings.camera_hfov_deg = float(
                camera_hfov.value or settings.camera_hfov_deg
            )
            settings.surface_height_m = float(
                surface_height.value
                if surface_height.value is not None
                else settings.surface_height_m
            )
            settings.distance_scale = float(distance_scale.value or settings.distance_scale)
            settings.alert_near_m = float(alert_near.value or settings.alert_near_m)
            settings.clip_threshold = float(
                clip_threshold.value or settings.clip_threshold
            )
            settings.alert_close_m = float(alert_close.value or settings.alert_close_m)
            self.settings = self.assistant.apply_settings(settings)
            measured = self.assistant.nearest_distance()
            estimate_text.value = (
                f"Current estimate: {measured:.2f} m"
                if measured
                else "Current estimate: no object detected"
            )
            self.page.update()

        def reset_alert_distances(event: ft.Event[ft.Control]) -> None:
            settings.alert_close_m = 0.6
            settings.alert_near_m = 1.0
            alert_close.value = 0.6
            alert_near.value = 1.0
            self.settings = self.assistant.apply_settings(settings)
            self.page.update()

        distance_scale = ft.Slider(
            key="set_distance_scale",
            min=0.20,
            max=3.0,
            divisions=56,
            value=settings.distance_scale,
            label="{value}×",
        )
        estimate = self.assistant.nearest_distance()
        estimate_text = ft.Text(
            f"Current estimate: {estimate:.2f} m" if estimate else "Current estimate: no object detected",
            size=12,
            color=ft.Colors.BLUE_GREY_600,
        )
        camera_height.on_change_end = apply_distance_settings
        camera_pitch.on_change_end = apply_distance_settings
        surface_height.on_change_end = apply_distance_settings
        distance_scale.on_change_end = apply_distance_settings
        alert_near.on_change_end = apply_distance_settings
        alert_close.on_change_end = apply_distance_settings

        true_distance = ft.TextField(
            key="set_true_distance",
            label="What is the real distance? (m)",
            dense=True,
            width=180,
        )

        def apply_calibration(event: ft.Event[ft.Control]) -> None:
            measured = self.assistant.nearest_distance()
            try:
                actual = float(true_distance.value or "")
            except ValueError:
                estimate_text.value = "Enter a number of metres, e.g. 0.33"
                self.page.update()
                return
            if not measured:
                estimate_text.value = "No object detected — point the camera at one first."
                self.page.update()
                return
            try:
                scale = calibrate_scale(measured, actual, settings.distance_scale)
            except ValueError:
                estimate_text.value = "Distances must be positive."
                self.page.update()
                return
            settings.distance_scale = scale
            self.settings = self.assistant.apply_settings(settings)
            distance_scale.value = scale
            before = measured
            after = self.assistant.nearest_distance()
            estimate_text.value = (
                f"Applied ×{scale:.2f}: {before:.2f} m → "
                f"{f'{after:.2f} m' if after else '—'}"
            )
            self.page.update()
        corridor = ft.Slider(
            key="set_corridor",
            min=0.10,
            max=1.0,
            divisions=9,
            value=settings.corridor,
            label="{value}",
        )
        alert_volume = ft.Slider(
            key="set_alert_volume",
            min=0.0,
            max=1.0,
            divisions=10,
            value=settings.alert_volume,
            label="{value}",
        )
        speech_volume = ft.Slider(
            key="set_speech_volume",
            min=0.0,
            max=1.0,
            divisions=10,
            value=settings.speech_volume,
            label="{value}",
        )
        speed = ft.Slider(
            key="set_speed",
            min=0.5,
            max=2.0,
            divisions=15,
            value=settings.speed,
            label="{value}",
        )
        voice = ft.Dropdown(
            key="set_voice",
            label="Voice",
            value=settings.voice,
            options=self._voice_options(),
        )
        describer = ft.Dropdown(
            key="set_describer",
            label="Description model",
            value=settings.describer,
            options=[
                ft.DropdownOption(key="auto", text="auto (SmolVLM2 if installed)"),
                *[
                    ft.DropdownOption(key=name, text=name)
                    for name in available_backends()
                ],
            ],
        )
        wake = sw(
            "set_wake",
            "Wake up (always listen for speech)",
            settings.wake_enabled,
        )
        wake_word = ft.TextField(
            key="set_wake_word",
            label="Wake phrase (optional)",
            value=settings.wake_word,
            dense=True,
        )
        hands_free = sw(
            "set_hands_free",
            "Answer without the wake phrase",
            settings.hands_free,
        )
        simulate_walk = sw(
            "set_nav_simulate",
            "Simulate walking (demo)",
            settings.nav_simulate_walk,
        )
        heading_offset = ft.Slider(
            key="set_heading_offset",
            min=-180,
            max=180,
            divisions=120,
            value=settings.nav_heading_offset_deg,
            label="{value}°",
        )
        ground_hint = ft.Text(
            "Stand at street level, then set the current altitude as ground.",
            size=self._sz(12),
            color=self._muted(ft.Colors.BLUE_GREY_500),
        )

        def set_ground(event: ft.Event[ft.Control]) -> None:
            altitude = self.assistant.last_floor.altitude_m
            if altitude is None:
                ground_hint.value = "No barometer reading yet. Wait for a reading."
            else:
                state = self.assistant.calibrate_ground(altitude)
                ground_hint.value = (
                    f"Ground set to {altitude:.1f} m; floor {state.floor or 0}."
                )
            self.page.update()
        voice_gate = sw(
            "set_voice_gate",
            "Only answer nearby voices",
            settings.voice_gate_enabled,
        )
        voice_max_distance = ft.Slider(
            key="set_voice_max_distance",
            min=0.5,
            max=3.0,
            divisions=25,
            value=settings.voice_max_distance_m,
            label="{value} m",
        )
        voice_snr = ft.Slider(
            key="set_voice_snr",
            min=0.0,
            max=12.0,
            divisions=24,
            value=settings.voice_gate_snr_db,
            label="{value} dB",
        )
        reference_db = settings.voice_reference_db
        calibrated = settings.voice_calibrated
        current_db = self.assistant.last_user_db or self.assistant.last_voice_db
        voice_hint = ft.Text(
            (
                f"Last voice: {current_db:.0f} dB. "
                if current_db is not None
                else ""
            )
            + f"Voice reference {reference_db:.0f} dB at "
            f"{settings.voice_reference_distance_m:.1f} m. Speak at that "
            "distance, then press the button.",
            size=self._sz(12),
            color=self._muted(ft.Colors.BLUE_GREY_500),
        )

        def learn_voice(event: ft.Event[ft.Control]) -> None:
            nonlocal reference_db, calibrated
            level = self.assistant.last_user_db
            if level is None:
                level = self.assistant.last_voice_db
            if level is None:
                voice_hint.value = (
                    "No voice measured yet. Close Settings, say one command, "
                    "then open Settings again."
                )
            else:
                reference_db = max(-70.0, min(-5.0, float(level)))
                calibrated = True
                voice_hint.value = (
                    f"Reference set to {reference_db:.0f} dB from your last "
                    f"voice. Press Save. A voice ~8 dB quieter counts as "
                    f"~{settings.voice_reference_distance_m * 2.5:.1f} m away."
                )
            self.page.update()

        learn_voice_button = ft.TextButton(
            content="Use my last voice level",
            key="learn_voice",
            on_click=learn_voice,
        )
        vad_threshold = ft.Slider(
            key="set_vad_threshold",
            min=0.15,
            max=0.85,
            divisions=14,
            value=settings.vad_threshold,
            label="{value}",
        )
        greet = sw("set_greet", "Greet me at startup", settings.greet_enabled)
        greet_name = ft.TextField(
            key="set_greet_name",
            label="My name",
            value=settings.greet_name,
            dense=True,
        )
        asr_backend = ft.Dropdown(
            key="set_asr",
            label="Speech recognition",
            value=settings.asr_backend,
            options=[
                ft.DropdownOption(key="parakeet", text="Parakeet 110M (accurate)"),
                *(
                    [ft.DropdownOption(key="zipformer", text="Zipformer (live partials)")]
                    if model_path("asr-zipformer-en", "tokens.txt").is_file()
                    else []
                ),
            ],
        )
        asr_repair = sw(
            "set_asr_repair",
            "Correct misheard words and commands",
            settings.asr_repair,
        )
        listen_seconds = ft.Slider(
            key="set_listen_seconds",
            min=2.0,
            max=20.0,
            divisions=18,
            value=settings.listen_seconds,
            label="{value} s",
        )
        clip_threshold = ft.Slider(
            key="set_clip_threshold",
            min=0.10,
            max=0.50,
            divisions=40,
            value=settings.clip_threshold,
            label="{value}",
        )
        vlm_detail = ft.Slider(
            key="set_vlm_detail",
            min=96,
            max=320,
            divisions=7,
            value=settings.vlm_detail,
            label="{value} px",
        )
        style = ft.Dropdown(
            key="set_alert_style",
            label="Alert style",
            value=settings.alert_style,
            options=[
                ft.DropdownOption(key=item.value, text=item.label)
                for item in AlertStyle
            ],
        )
        alerts = sw(
            "set_alerts", "Alarm sounds for path alerts", settings.alerts_enabled
        )
        vehicle_alerts = sw(
            "set_vehicle_alerts",
            "Vehicle approaching warnings",
            settings.vehicle_alerts_enabled,
        )
        fall_alerts = sw(
            "set_fall_alerts",
            "Possible-fall warnings",
            settings.fall_alerts_enabled,
        )
        speech = sw("set_speech", "Speak answers", settings.speech_enabled)
        haptics = sw("set_haptics", "Haptics", settings.haptics_enabled)

        def label(text: str) -> ft.Control:
            return ft.Text(
                text,
                size=self._sz(12),
                color=self._muted(ft.Colors.BLUE_GREY_500),
            )

        def save(event: ft.Event[ft.Control]) -> None:
            settings.confidence = float(confidence.value or settings.confidence)
            settings.min_size_ratio = float(min_size.value or settings.min_size_ratio)
            settings.camera_height_m = float(camera_height.value or settings.camera_height_m)
            settings.camera_pitch_deg = float(camera_pitch.value or settings.camera_pitch_deg)
            settings.camera_hfov_deg = float(
                camera_hfov.value or settings.camera_hfov_deg
            )
            settings.surface_height_m = float(
                surface_height.value
                if surface_height.value is not None
                else settings.surface_height_m
            )
            settings.distance_scale = float(distance_scale.value or settings.distance_scale)
            settings.alert_near_m = float(alert_near.value or settings.alert_near_m)
            settings.clip_threshold = float(
                clip_threshold.value or settings.clip_threshold
            )
            settings.alert_close_m = float(alert_close.value or settings.alert_close_m)
            settings.corridor = float(corridor.value or settings.corridor)
            settings.alert_volume = float(alert_volume.value or 0.0)
            settings.speech_volume = float(speech_volume.value or 0.0)
            settings.speed = float(speed.value or settings.speed)
            settings.voice = voice.value or settings.voice
            settings.describer = describer.value or settings.describer
            settings.wake_enabled = bool(wake.value)
            settings.wake_word = (wake_word.value or settings.wake_word).strip()
            settings.greet_enabled = bool(greet.value)
            settings.greet_name = (greet_name.value or settings.greet_name).strip()
            settings.asr_backend = asr_backend.value or settings.asr_backend
            settings.asr_repair = bool(asr_repair.value)
            settings.vlm_detail = int(vlm_detail.value or settings.vlm_detail)
            settings.listen_seconds = float(listen_seconds.value or settings.listen_seconds)
            settings.clip_threshold = float(
                clip_threshold.value or settings.clip_threshold
            )
            settings.alert_style = style.value or settings.alert_style
            settings.alerts_enabled = bool(alerts.value)
            settings.vehicle_alerts_enabled = bool(vehicle_alerts.value)
            settings.fall_alerts_enabled = bool(fall_alerts.value)
            settings.speech_enabled = bool(speech.value)
            settings.haptics_enabled = bool(haptics.value)
            settings.ui_scale = float(ui_scale.value or settings.ui_scale)
            settings.high_contrast = bool(high_contrast.value)
            settings.hands_free = bool(hands_free.value)
            settings.nav_simulate_walk = bool(simulate_walk.value)
            settings.nav_heading_offset_deg = float(
                heading_offset.value or 0.0
            )
            settings.voice_gate_enabled = bool(voice_gate.value)
            settings.voice_max_distance_m = float(
                voice_max_distance.value or settings.voice_max_distance_m
            )
            settings.voice_gate_snr_db = float(
                voice_snr.value
                if voice_snr.value is not None
                else settings.voice_gate_snr_db
            )
            settings.voice_reference_db = max(-70.0, min(-5.0, float(reference_db)))
            settings.voice_calibrated = calibrated
            settings.vad_threshold = float(
                vad_threshold.value or settings.vad_threshold
            )
            self.settings = self.assistant.apply_settings(settings)
            error = self.assistant.settings_error
            if error:
                # Keep the dialog open so Save can be retried after fixing the
                # config directory; a silent revert on restart is the bug we
                # are avoiding.
                self.page.show_dialog(
                    ft.SnackBar(
                        ft.Text(
                            error,
                            size=self._sz(14),
                            color=ft.Colors.WHITE,
                        ),
                        bgcolor=ft.Colors.RED_900,
                        duration=5000,
                    )
                )
                try:
                    self.page.run_task(self.assistant.say, error)
                except Exception:  # pragma: no cover - headless test page
                    pass
                return

            self._settings_saved = True
            self._settings_snapshot = None
            self._settings_open = False
            self._close_settings_dialog()
            # Text size and contrast are baked into the layout; rebuild it            # only when one of them changed.
            if (
                self.settings.ui_scale != self._ui_scale
                or self.settings.high_contrast != self._high_contrast
            ):
                self._rebuild_ui()
            else:
                self.mute_button.icon = (
                    ft.Icons.VOLUME_UP
                    if self.settings.alerts_enabled
                    else ft.Icons.VOLUME_OFF
                )
                self.page.update()
            self.page.show_dialog(
                ft.SnackBar(
                    ft.Text(
                        "Settings saved.",
                        size=self._sz(14),
                        color=ft.Colors.WHITE,
                    ),
                    bgcolor=ft.Colors.GREEN_800,
                    duration=3000,
                )
            )
            # The SnackBar is not readable by a blind user. Speak the outcome;
            # the wake loop is paused while the confirmation is playing.
            try:
                self.page.run_task(self.assistant.say, "Settings saved.")
            except Exception:  # pragma: no cover - headless test page
                pass

        async def test_voice(event: ft.Event[ft.Control]) -> None:
            settings.voice = voice.value or settings.voice
            settings.speed = float(speed.value or settings.speed)
            settings.speech_volume = float(speech_volume.value or 0.0)
            self.settings = self.assistant.apply_settings(settings)
            await self.assistant.say("Vision assist is ready to help.")

        dialog = ft.AlertDialog(
            modal=False,
            title=ft.Text("Settings"),
            on_dismiss=self._mark_settings_closed,
            content=ft.Container(
                width=min(460 * self.settings.ui_scale, 620),
                content=ft.Column(
                    tight=True,
                    scroll=ft.ScrollMode.AUTO,
                    spacing=6,
                    controls=[
                        label("Text size (accessibility)"),
                        ui_scale,
                        high_contrast,
                        label("Detection confidence"),
                        confidence,
                        label("Minimum object size (share of frame)"),
                        min_size,
                        label("Camera height above floor"),
                        camera_height,
                        ft.Row(
                            [
                                ft.TextButton(
                                    content="Laptop on a desk",
                                    key="preset_laptop",
                                    on_click=preset_laptop,
                                ),
                                ft.TextButton(
                                    content="Wearable",
                                    key="preset_wearable",
                                    on_click=preset_wearable,
                                ),
                            ],
                            spacing=4,
                        ),
                        label("Camera downward tilt"),
                        camera_pitch,
                        label("Camera horizontal field of view"),
                        camera_hfov,
                        label("Objects rest on a surface at (0 = floor, 0.75 = desk)"),
                        surface_height,
                        label("Warn from this distance"),
                        alert_near,
                        label("Close warning at this distance"),
                        alert_close,
                        ft.Row(
                            [
                                ft.TextButton(
                                    content="Reset to 1.0 m / 0.6 m",
                                    on_click=reset_alert_distances,
                                )
                            ],
                            alignment=ft.MainAxisAlignment.START,
                        ),
                        label("Distance scale (calibration)"),
                        distance_scale,
                        estimate_text,
                        ft.Row(
                            [
                                true_distance,
                                ft.FilledButton(
                                    content="Calibrate",
                                    key="apply_calibration",
                                    on_click=apply_calibration,
                                ),
                            ],
                            spacing=8,
                        ),
                        ft.Text(
                            "Place an object at a measured distance, read the "
                            "estimate above, then enter the true value. The "
                            "ground-plane model assumes floor contact; a desk "
                            "webcam needs this correction.",
                            size=11,
                            color=ft.Colors.BLUE_GREY_400,
                        ),
                        label("Alert corridor (0.35 = middle third)"),
                        corridor,
                        label("Alert volume"),
                        alert_volume,
                        label("Speech volume"),
                        speech_volume,
                        label("Speech speed"),
                        speed,
                        voice,
                        describer,
                        wake,
                        wake_word,
                        hands_free,
                        simulate_walk,
                        label("Compass offset (if turns are mirrored)"),
                        heading_offset,
                        ft.Row(
                            [
                                ft.TextButton(
                                    content="Use current altitude as ground",
                                    on_click=set_ground,
                                )
                            ],
                            alignment=ft.MainAxisAlignment.START,
                        ),
                        ground_hint,
                        label("Map data © OpenStreetMap contributors (ODbL 1.0)"),
                        label("Nearby voice gate (hands-free)"),
                        voice_gate,
                        label("Ignore voices farther than"),
                        voice_max_distance,
                        label("Voice must be this far above room noise"),
                        voice_snr,
                        ft.Row(
                            [learn_voice_button],
                            alignment=ft.MainAxisAlignment.START,
                        ),
                        voice_hint,
                        greet,
                        greet_name,
                        label("Voice detection threshold (lower = more sensitive)"),
                        vad_threshold,
                        label("Open-vocabulary match threshold"),
                        clip_threshold,
                        label("Description detail (higher = sharper)"),
                        vlm_detail,
                        label("Speech recognition backend"),
                        asr_backend,
                        asr_repair,
                        label("Recording cap (auto-stops on silence)"),
                        listen_seconds,
                        style,
                        alerts,
                        vehicle_alerts,
                        fall_alerts,
                        speech,
                        haptics,
                        ft.Row(
                            [ft.TextButton(content="Test voice", on_click=test_voice)],
                            alignment=ft.MainAxisAlignment.START,
                        ),
                    ],
                ),
            ),
            actions=[
                ft.TextButton(content="Cancel", on_click=self._cancel_settings),
                ft.FilledButton(content="Save", key="save_settings", on_click=save),
            ],
        )
        return dialog


def main(page: ft.Page) -> None:
    app = VisionAssistApp(page)
    app.mount()
