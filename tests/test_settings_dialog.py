# Author: David Li, SISHK

"""Construct the settings dialog without a Flet session.

Control kwargs are only validated when a control is built, so this catches
typos that a boot smoke test cannot reach (the dialog opens on click).
"""

from __future__ import annotations

import copy

import flet as ft
import pytest

from adapters.models.fake import FakeDescriber
from adapters.speech import ParadeeTts
from app.assistant import Assistant
from domain import Settings
from ui.app import VisionAssistApp


class StubSource:
    name = "stub"
    error = None

    def start(self):
        return None

    def stop(self):
        return None

    def latest(self):
        return None


class StubDetector:
    name = "stub"
    error = None
    confidence = 0.5

    def load(self):
        return None

    def detect(self, image):
        return []


@pytest.fixture
def app() -> VisionAssistApp:
    instance = object.__new__(VisionAssistApp)
    instance.settings = Settings()
    instance.tts = ParadeeTts()
    instance._ui_scale = instance.settings.ui_scale
    instance._high_contrast = instance.settings.high_contrast
    instance.assistant = Assistant(
        settings=instance.settings,
        source=StubSource(),
        detector=StubDetector(),
        describer=FakeDescriber(),
    )
    return instance


class FakePage:
    """Enough of ft.Page for the Save handler."""

    def __init__(self):
        self.dialogs = []

    def pop_dialog(self):
        return None

    def show_dialog(self, dialog):
        self.dialogs.append(dialog)

    def update(self):
        return None

    def run_task(self, handler, *args, **kwargs):
        # Do not leave an un-awaited coroutine behind in the sync test.
        result = handler(*args, **kwargs)
        close = getattr(result, "close", None)
        if close is not None:
            close()
        return None


def _controls_by_key(dialog: ft.AlertDialog) -> dict[str, ft.Control]:
    def walk(items):
        for item in items:
            yield item
            for attribute in ("controls", "content"):
                nested = getattr(item, attribute, None)
                if isinstance(nested, list):
                    yield from walk(nested)
                elif isinstance(nested, ft.Control):
                    yield from walk([nested])

    return {
        control.key: control
        for control in walk(dialog.content.content.controls)
        if getattr(control, "key", None)
    }


def test_settings_dialog_builds(app: VisionAssistApp):
    dialog = app._build_settings_dialog()
    assert isinstance(dialog, ft.AlertDialog)
    assert dialog.actions
    assert dialog.content is not None


def test_settings_dialog_offers_every_alert_style(app: VisionAssistApp):
    dialog = app._build_settings_dialog()
    controls = dialog.content.content.controls

    def walk(items):
        for item in items:
            if isinstance(item, ft.Dropdown) and item.key == "set_alert_style":
                yield item
            for attribute in ("controls", "content"):
                nested = getattr(item, attribute, None)
                if isinstance(nested, list):
                    yield from walk(nested)
                elif isinstance(nested, ft.Control):
                    yield from walk([nested])

    dropdowns = list(walk(controls))
    assert dropdowns, "alert style dropdown not found"
    keys = [option.key for option in dropdowns[0].options]
    assert keys == ["soft", "ticks", "voice", "haptic", "off"]
    assert dropdowns[0].value == "soft"


def test_save_persists_hands_free_and_alerts(app: VisionAssistApp):
    app.page = FakePage()
    app.mute_button = ft.IconButton()
    dialog = app._build_settings_dialog()
    controls = _controls_by_key(dialog)
    controls["set_hands_free"].value = False
    controls["set_alerts"].value = False
    controls["set_vehicle_alerts"].value = False
    controls["set_fall_alerts"].value = False
    # Keep the accessibility values unchanged: changing them rebuilds the
    # whole page, which this headless fixture does not model.
    controls["set_ui_scale"].value = 1.0
    controls["set_high_contrast"].value = False

    dialog.actions[1].on_click(None)

    assert app.settings.hands_free is False
    assert app.settings.alerts_enabled is False
    assert app.settings.vehicle_alerts_enabled is False
    assert app.settings.fall_alerts_enabled is False
    loaded = Settings.load()
    assert loaded.hands_free is False
    assert loaded.alerts_enabled is False
    assert loaded.vehicle_alerts_enabled is False
    assert loaded.fall_alerts_enabled is False
    # Save acknowledges itself and shows any persistence error.
    assert app.page.dialogs
    assert app.assistant.settings_error is None


def test_save_persists_nav_simulate_switch(app: VisionAssistApp):
    app.page = FakePage()
    app.mute_button = ft.IconButton()
    dialog = app._build_settings_dialog()
    controls = _controls_by_key(dialog)
    controls["set_nav_simulate"].value = False
    controls["set_ui_scale"].value = 1.0
    controls["set_high_contrast"].value = False

    dialog.actions[1].on_click(None)

    assert app.settings.nav_simulate_walk is False
    assert Settings.load().nav_simulate_walk is False


def test_save_persists_voice_gate_and_calibration(app: VisionAssistApp):
    app.page = FakePage()
    app.mute_button = ft.IconButton()
    app.assistant.last_user_db = -26.0
    dialog = app._build_settings_dialog()
    controls = _controls_by_key(dialog)
    controls["set_voice_gate"].value = True
    controls["set_voice_max_distance"].value = 2.0
    controls["set_voice_snr"].value = 4.0
    controls["set_ui_scale"].value = 1.0
    controls["set_high_contrast"].value = False
    controls["learn_voice"].on_click(None)

    dialog.actions[1].on_click(None)

    loaded = Settings.load()
    assert loaded.voice_gate_enabled is True
    assert loaded.voice_max_distance_m == 2.0
    assert loaded.voice_gate_snr_db == 4.0
    assert loaded.voice_reference_db == -26.0
    assert loaded.voice_calibrated is True


def test_save_persists_transit_repair_switch(app: VisionAssistApp):
    app.page = FakePage()
    app.mute_button = ft.IconButton()
    dialog = app._build_settings_dialog()
    controls = _controls_by_key(dialog)
    controls["set_asr_repair"].value = False
    controls["set_ui_scale"].value = 1.0
    controls["set_high_contrast"].value = False

    dialog.actions[1].on_click(None)

    assert app.settings.asr_repair is False
    assert Settings.load().asr_repair is False


def test_save_persists_camera_fov_and_description_detail(app: VisionAssistApp):
    app.page = FakePage()
    app.mute_button = ft.IconButton()
    dialog = app._build_settings_dialog()
    controls = _controls_by_key(dialog)
    controls["set_camera_hfov"].value = 80.0
    controls["set_vlm_detail"].value = 192
    controls["set_ui_scale"].value = 1.0
    controls["set_high_contrast"].value = False

    dialog.actions[1].on_click(None)

    loaded = Settings.load()
    assert loaded.camera_hfov_deg == 80.0
    assert loaded.vlm_detail == 192


def test_cancel_restores_settings_changed_by_live_controls(app: VisionAssistApp):
    app.page = FakePage()
    app.mute_button = ft.IconButton()
    app._settings_open = True
    app._settings_dialog = None
    app._settings_saved = False
    app._settings_snapshot = copy.deepcopy(app.settings)
    app._refresh_status = lambda: None

    # The geometry sliders/presets apply and save immediately. Cancel must
    # put the values from the moment the dialog opened back.
    app.settings.camera_height_m = 1.6
    app.assistant.apply_settings(app.settings)
    app._cancel_settings(None)

    assert app.settings.camera_height_m == 1.1
