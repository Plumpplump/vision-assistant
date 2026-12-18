# Author: David Li, SISHK

"""Speech adapters: ASR, VAD, microphone, TTS and earcons."""

from .sherpa_compat import preload as _preload_sherpa

_preload_sherpa()

from .asr import Asr, AsrError, ParakeetAsr, UnavailableAsr, ZipformerAsr, create_asr
from .audio import (
    AudioConditioner,
    estimate_distance_m,
    noise_floor_db,
    normalize_peak,
    rms_db,
    voice_is_near,
)
from .earcons import Earcons
from .microphone import (
    Microphone,
    MicrophoneError,
    FletAudioRecorderMicrophone,
    NullMicrophone,
    create_microphone,
)
from .paradee import DEFAULT_VOICE, ParadeeTts, TtsError
from .vad import LiveEndpoint, PassthroughSegmenter, SpeechSegmenter

__all__ = [
    "Asr",
    "AsrError",
    "AudioConditioner",
    "DEFAULT_VOICE",
    "Earcons",
    "estimate_distance_m",
    "noise_floor_db",
    "normalize_peak",
    "rms_db",
    "voice_is_near",
    "LiveEndpoint",
    "Microphone",
    "MicrophoneError",
    "NullMicrophone",
    "ParadeeTts",
    "ParakeetAsr",
    "PassthroughSegmenter",
    "FletAudioRecorderMicrophone",
    "SpeechSegmenter",
    "TtsError",
    "UnavailableAsr",
    "ZipformerAsr",
    "create_asr",
    "create_microphone",
]
