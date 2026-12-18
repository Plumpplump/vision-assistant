# Author: David Li, SISHK

"""Audio source selection: temp files on desktop/mobile, bytes on web."""

from pathlib import Path

import pytest

from ui.audio import FletSpeaker


class FakePage:
    web = False

    def __init__(self):
        self.services = []

    def update(self):
        pass


class FakeWebPage(FakePage):
    web = True


def test_byte_sources_become_reusable_files():
    speaker = FletSpeaker(FakePage(), tts=None)
    wav = b"RIFF....WAVEfake"
    first = speaker._media_source(wav)
    second = speaker._media_source(wav)
    assert isinstance(first, str)
    assert first == second
    assert Path(first).read_bytes() == wav


def test_web_keeps_raw_bytes():
    speaker = FletSpeaker(FakeWebPage(), tts=None)
    wav = b"RIFF....WAVEfake"
    assert speaker._media_source(wav) is wav


@pytest.mark.asyncio
async def test_ducking_restores_the_configured_alert_volume():
    speaker = FletSpeaker(FakePage(), tts=None)
    await speaker._loop_alert(b"RIFF....WAVEfake", 0.45, 0.0)
    assert speaker._alert is not None
    assert speaker._alert_volume == 0.45

    await speaker.duck_alerts(True)
    assert speaker._alert.volume == pytest.approx(0.45 * 0.12)

    await speaker.duck_alerts(False)
    assert speaker._alert.volume == pytest.approx(0.45)


@pytest.mark.asyncio
async def test_new_alert_starts_ducked_if_user_is_talking():
    speaker = FletSpeaker(FakePage(), tts=None)
    await speaker.duck_alerts(True)
    await speaker._loop_alert(b"RIFF....WAVEfake", 0.45, 0.0)
    assert speaker._alert is not None
    assert speaker._alert.volume == pytest.approx(0.45 * 0.12)

    await speaker.duck_alerts(False)
    assert speaker._alert.volume == pytest.approx(0.45)


def test_wav_duration_is_read_from_the_header():
    import io
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\0\0" * 8000)
    speaker = FletSpeaker(FakePage(), tts=None)
    assert speaker._wav_duration(buffer.getvalue()) == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_speech_completion_releases_the_speak_wait():
    from types import SimpleNamespace

    import flet_audio as fta

    speaker = FletSpeaker(FakePage(), tts=None)
    speaker._speech_done.clear()
    speaker._on_speech_state(SimpleNamespace(state=fta.AudioState.COMPLETED))
    assert speaker._speech_done.is_set()

    # An interrupted playback (Stop button) must release the waiter too.
    speaker._speech_done.clear()
    await speaker.stop()
    assert speaker._speech_done.is_set()


def test_level_helpers_and_proximity_gate():
    import numpy as np

    from adapters.speech.audio import (
        estimate_distance_m,
        noise_floor_db,
        rms_db,
        voice_is_near,
    )

    assert rms_db(np.ones(1600, dtype=np.float32)) == pytest.approx(0.0)
    # -6 dB is 2x the distance in the inverse-square estimate.
    assert estimate_distance_m(-40.0, -34.0, 0.6) == pytest.approx(1.2, rel=0.01)

    silence = np.full(16000, 0.001, dtype=np.float32)
    speech = np.concatenate(
        [silence, np.full(16000, 0.1, dtype=np.float32), silence]
    )
    floor = noise_floor_db(speech)
    assert floor < -50.0

    near, distance = voice_is_near(-26, -38, -34, 0.6, 1.5, 6)
    assert near is True
    assert distance < 1.0

    far, distance = voice_is_near(-44, -38, -34, 0.6, 1.5, 6)
    assert far is False
    assert distance > 1.5

    # Loud enough by distance, but only 1 dB above the room: reject it.
    noisy, _ = voice_is_near(-36, -35, -34, 0.6, 1.5, 6)
    assert noisy is False
