# Author: David Li, SISHK

"""Voice activity detection with the Silero ONNX model on onnxruntime.

sherpa-onnx bundles its own ONNX Runtime. Loading that library next to the
Python ``onnxruntime`` package used by YOLO/TTS/CLIP/Qwen corrupts the models
and can crash the process. The ASR worker owns sherpa; this module keeps VAD on
the normal onnxruntime stack so the main process never imports sherpa.

The Silero graph takes 512-sample windows at 16 kHz, a recurrent state, and the
sample rate. Two rules matter:

* feed fixed 512-sample windows, not whole recordings;
* trimming keeps the contiguous span from the first to the last speech window,
  so pauses inside a sentence are preserved.
"""

from __future__ import annotations

import threading

import numpy as np

try:
    import onnxruntime as ort
except Exception as exc:  # pragma: no cover - optional import failure
    ort = None
    _ORT_IMPORT_ERROR = str(exc)
else:
    _ORT_IMPORT_ERROR = ""

from adapters.paths import model_path

SAMPLE_RATE = 16000
WINDOW = 512
# Keep enough context around the detected speech. 300 ms preserves word onsets.
PAD_SAMPLES = 4800
STATE_SHAPE = (2, 1, 128)


class SegmenterError(Exception):
    pass


class _SileroVad:
    """One Silero VAD session with the model's recurrent state."""

    def __init__(self, model_file, threshold: float) -> None:
        if ort is None:
            raise SegmenterError(f"onnxruntime unavailable: {_ORT_IMPORT_ERROR}")
        if not model_file.is_file():
            raise SegmenterError(f"Silero VAD model missing: {model_file}")
        self._session = ort.InferenceSession(
            str(model_file), providers=["CPUExecutionProvider"]
        )
        self._threshold = float(threshold)
        self._lock = threading.Lock()
        self._state = np.zeros(STATE_SHAPE, dtype=np.float32)

    def reset(self) -> None:
        with self._lock:
            self._state = np.zeros(STATE_SHAPE, dtype=np.float32)

    def prob(self, window: np.ndarray) -> float:
        audio = np.ascontiguousarray(window, dtype=np.float32).reshape(1, -1)
        with self._lock:
            output, self._state = self._session.run(
                None,
                {
                    "input": audio,
                    "state": self._state,
                    "sr": np.asarray(SAMPLE_RATE, dtype=np.int64),
                },
            )
        return float(output.reshape(-1)[0])


def _windows(audio: np.ndarray):
    """Yield (start, end, 512-sample window), padding the tail."""
    for start in range(0, audio.size, WINDOW):
        end = min(audio.size, start + WINDOW)
        chunk = audio[start:end]
        if chunk.size < WINDOW:
            chunk = np.pad(chunk, (0, WINDOW - chunk.size))
        yield start, end, chunk


def _span_audio(audio: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray | None:
    if not spans:
        return None
    start = max(0, spans[0][0] - PAD_SAMPLES)
    end = min(audio.size, spans[-1][1] + PAD_SAMPLES)
    if end <= start:
        return None
    return np.ascontiguousarray(audio[start:end], dtype=np.float32)


class SpeechSegmenter:
    name = "silero-vad"

    def __init__(
        self,
        model_file=None,
        threshold: float = 0.5,
        min_silence: float = 0.3,
        min_speech: float = 0.15,
        max_speech: float = 15.0,
    ) -> None:
        self._model = model_file or model_path("silero-vad", "silero_vad.onnx")
        self._threshold = float(threshold)
        self._min_silence = float(min_silence)
        self._min_speech = float(min_speech)
        self._max_speech = float(max_speech)
        self._vad: _SileroVad | None = None
        self._lock = threading.Lock()

    @property
    def error(self) -> str | None:
        if ort is None:
            return f"onnxruntime unavailable: {_ORT_IMPORT_ERROR}"
        if not self._model.is_file():
            return f"Silero VAD model missing: {self._model}"
        return None

    def trim(
        self, samples: np.ndarray, threshold: float | None = None
    ) -> np.ndarray | None:
        """Return the spoken span, or ``None`` when nothing was said."""
        if self.error:
            raise SegmenterError(self.error)
        audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        if audio.size < int(SAMPLE_RATE * 0.2):
            return None
        threshold = self._threshold if threshold is None else float(threshold)
        with self._lock:
            if self._vad is None:
                self._vad = _SileroVad(self._model, threshold)
            else:
                self._vad._threshold = threshold
                self._vad.reset()
            spans = [
                (start, end)
                for start, end, chunk in _windows(audio)
                if self._vad.prob(chunk) >= threshold
            ]
        speech = _span_audio(audio, spans)
        if speech is None or speech.size < int(SAMPLE_RATE * self._min_speech):
            return None
        return speech


class LiveEndpoint:
    """Streaming end-of-utterance detector used while recording.

    The Talk button becomes hands-free: the user speaks and stops, and this
    class reports ``finished`` after ``silence`` seconds without speech. It also
    keeps the raw audio so the same pass can return the spoken span.
    """

    def __init__(
        self,
        model_file=None,
        threshold: float = 0.4,
        silence: float = 0.9,
        min_speech: float = 0.2,
        max_seconds: float = 30.0,
    ) -> None:
        if ort is None:
            raise SegmenterError(f"onnxruntime unavailable: {_ORT_IMPORT_ERROR}")
        model_file = model_file or model_path("silero-vad", "silero_vad.onnx")
        self._vad = _SileroVad(model_file, threshold)
        self._threshold = float(threshold)
        self.window = WINDOW
        self._silence_limit = int(silence * SAMPLE_RATE)
        self._min_speech = int(min_speech * SAMPLE_RATE)
        self._pending = np.zeros(0, dtype=np.float32)
        self._raw: list[np.ndarray] = []
        self._spans: list[tuple[int, int]] = []
        self._total = 0
        self._speech_samples = 0
        self._silence_samples = 0
        self.finished = False
        self._speech: np.ndarray | None = None

    @property
    def started(self) -> bool:
        """Whether any speech has been heard yet."""
        return self._speech_samples > 0

    def accept(self, block: np.ndarray) -> bool:
        """Feed a recording block; returns True when the utterance ended."""
        if self.finished:
            return True
        audio = np.asarray(block, dtype=np.float32).reshape(-1)
        if audio.size:
            self._raw.append(audio)
            self._pending = np.concatenate([self._pending, audio])
        while self._pending.size >= WINDOW:
            chunk = self._pending[:WINDOW]
            self._pending = self._pending[WINDOW:]
            start = self._total
            self._total += WINDOW
            if self._vad.prob(chunk) >= self._threshold:
                self._speech_samples += WINDOW
                self._silence_samples = 0
                self._spans.append((start, self._total))
            elif self._speech_samples:
                self._silence_samples += WINDOW
        if (
            self._speech_samples >= self._min_speech
            and self._silence_samples >= self._silence_limit
        ):
            self.finished = True
        return self.finished

    def speech(self) -> np.ndarray | None:
        """The spoken span of everything fed so far."""
        if self._speech is not None:
            return self._speech
        if not self._raw:
            return None
        # Process the final partial window so a word ending mid-window is kept.
        if self._pending.size:
            start = self._total
            end = start + int(self._pending.size)
            chunk = np.pad(
                self._pending, (0, WINDOW - self._pending.size)
            )
            if self._vad.prob(chunk) >= self._threshold:
                self._spans.append((start, end))
            self._total = end
            self._pending = np.zeros(0, dtype=np.float32)
        raw = np.concatenate(self._raw)
        speech = _span_audio(raw, self._spans)
        if speech is None or speech.size < int(SAMPLE_RATE * 0.2):
            return None
        self._speech = speech
        return speech


class PassthroughSegmenter:
    """Test double: accepts whatever it is given."""

    name = "passthrough"
    error = None

    def trim(self, samples: np.ndarray, threshold: float | None = None) -> np.ndarray | None:
        return samples if len(samples) else None
