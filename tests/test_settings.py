# Author: David Li, SISHK

from domain.settings import Settings


def test_defaults_are_sane():
    settings = Settings()
    assert settings.alerts_enabled is False
    assert 0.0 < settings.confidence < 1.0
    assert settings.voice == "af_heart"
    assert settings.alert_style == "soft"
    assert settings.alert_volume <= 0.5  # quiet by default
    assert settings.wake_word == "hey vision"
    assert settings.distance_scale == 1.0
    assert settings.surface_height_m == 0.75
    assert settings.camera_height_m == 1.1
    assert settings.alert_near_m == 1.0
    assert settings.alert_close_m == 0.6
    assert settings.corridor == 0.35
    assert settings.greet_name == "David"


def test_roundtrip(tmp_path):
    path = tmp_path / "settings.json"
    original = Settings(confidence=0.6, corridor=0.35, voice="am_puck", speed=1.2)
    original.save(path)

    loaded = Settings.load(path)
    assert loaded.confidence == 0.6
    assert loaded.corridor == 0.35
    assert loaded.voice == "am_puck"
    assert loaded.speed == 1.2


def test_load_missing_file_returns_defaults(tmp_path):
    assert Settings.load(tmp_path / "nope.json") == Settings()


def test_load_corrupt_file_returns_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")
    assert Settings.load(path) == Settings()


def test_load_non_object_json_returns_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    assert Settings.load(path) == Settings()


def test_load_wrong_value_types_keeps_valid_fields(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(
        '{"confidence": "high", "corridor": 0.4, "voice": 42}',
        encoding="utf-8",
    )
    loaded = Settings.load(path)
    assert loaded.confidence == Settings().confidence
    assert loaded.corridor == 0.4
    assert loaded.voice == Settings().voice


def test_unknown_keys_are_ignored(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"confidence": 0.5, "from_the_future": true}', encoding="utf-8")
    loaded = Settings.load(path)
    assert loaded.confidence == 0.5


def test_values_are_clamped():
    settings = Settings(confidence=5.0, speed=9.0, alert_volume=-1.0).normalized()
    assert settings.confidence == 0.95
    assert settings.speed == 2.0
    assert settings.alert_volume == 0.0


def test_accessibility_and_hands_free_defaults():
    settings = Settings()
    assert settings.hands_free is True
    assert settings.ui_scale == 1.0
    assert settings.high_contrast is False
    assert settings.vad_threshold == 0.4


def test_accessibility_and_vad_are_clamped():
    settings = Settings(
        ui_scale=5.0, vad_threshold=0.0, high_contrast=True, hands_free=False
    ).normalized()
    assert settings.ui_scale == 1.8
    assert settings.vad_threshold == 0.15
    assert settings.high_contrast is True
    assert settings.hands_free is False


def test_older_settings_file_keeps_new_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"wake_enabled": true, "wake_word": "hey vision"}', encoding="utf-8")
    loaded = Settings.load(path)
    assert loaded.hands_free is True
    assert loaded.ui_scale == 1.0
    assert loaded.vad_threshold == 0.4


def test_voice_gate_defaults():
    settings = Settings()
    assert settings.voice_gate_enabled is True
    assert settings.voice_max_distance_m == 1.5
    assert settings.voice_reference_db == -28.0
    assert settings.voice_reference_distance_m == 0.6
    assert settings.voice_gate_snr_db == 6.0
    assert settings.voice_calibrated is False


def test_voice_gate_values_are_clamped():
    settings = Settings(
        voice_max_distance_m=99.0,
        voice_reference_db=0.0,
        voice_reference_distance_m=0.0,
        voice_gate_snr_db=99.0,
    ).normalized()
    assert settings.voice_max_distance_m == 5.0
    assert settings.voice_reference_db == -5.0
    assert settings.voice_reference_distance_m == 0.2
    assert settings.voice_gate_snr_db == 20.0


def test_blank_wake_word_and_greeting_name_fall_back_to_defaults():
    settings = Settings(
        wake_word="   ", greet_name="", describer="", asr_backend=""
    ).normalized()
    assert settings.wake_word == "hey vision"
    assert settings.greet_name == "David"
    assert settings.describer == "auto"
    assert settings.asr_backend == "parakeet"


def test_vlm_detail_is_clamped_to_a_multiple_of_32():
    assert Settings(vlm_detail=170).normalized().vlm_detail == 160
    assert Settings(vlm_detail=1000).normalized().vlm_detail == 320
    assert Settings(vlm_detail=32).normalized().vlm_detail == 96
