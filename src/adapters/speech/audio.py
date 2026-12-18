# Author: David Li, SISHK

"""Small, dependency-free audio conditioning helpers.

The laptop microphones used for the demo pick up a strong low-frequency rumble
(a fan or desk hum around 100–130 Hz). It dominates the noise floor, so Silero
VAD sees "speech" in an empty room and Parakeet transcribes the noise as fluent
nonsense. A gentle high-pass filter removes that band before both models, and a
peak normaliser makes a quiet speaker use the full input range.

No scipy: a two-pole biquad is a dozen lines and runs at microphone block rate.
"""

from __future__ import annotations

import math

import numpy as np

SAMPLE_RATE = 16000
HIGHPASS_HZ = 90.0
PEAK_TARGET = 0.9
DB_FLOOR = 1e-4  # -80 dBFS; avoids log(0) for digital silence


def _biquad_highpass(sample_rate: float, cutoff: float) -> tuple[list[float], list[float]]:
    """Second-order Butterworth high-pass coefficients (RBJ cookbook)."""
    w0 = 2.0 * np.pi * cutoff / sample_rate
    alpha = np.sin(w0) / (2.0 * np.sqrt(0.5))
    cos_w0 = np.cos(w0)
    a0 = 1.0 + alpha
    b = [(1.0 + cos_w0) / 2.0, -(1.0 + cos_w0), (1.0 + cos_w0) / 2.0]
    a = [1.0, -2.0 * cos_w0, 1.0 - alpha]
    return [value / a0 for value in b], [value / a0 for value in a]


class AudioConditioner:
    """Streaming high-pass filter, safe to feed 20–100 ms blocks.

    The filter state carries across blocks, so block boundaries do not click.
    Call :meth:`reset` between recordings so a previous utterance's tail does
    not leak into the next one.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        cutoff_hz: float = HIGHPASS_HZ,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.cutoff_hz = float(cutoff_hz)
        self._b, self._a = _biquad_highpass(self.sample_rate, self.cutoff_hz)
        self.reset()

    def reset(self) -> None:
        self._x1 = 0.0
        self._x2 = 0.0
        self._y1 = 0.0
        self._y2 = 0.0

    def process(self, samples: np.ndarray) -> np.ndarray:
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return audio
        b, a = self._b, self._a
        # Python loop only as a fallback; numpy does not provide an IIR filter.
        # Blocks are <= a few thousand samples, so this stays ~1 ms.
        out = np.empty_like(audio)
        x1, x2, y1, y2 = self._x1, self._x2, self._y1, self._y2
        for i, x in enumerate(audio.tolist()):
            y = b[0] * x + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
            out[i] = y
            x2, x1 = x1, x
            y2, y1 = y1, y
        self._x1, self._x2, self._y1, self._y2 = x1, x2, y1, y2
        return out


def normalize_peak(samples: np.ndarray, target: float = PEAK_TARGET) -> np.ndarray:
    """Scale an utterance so its loudest sample sits at ``target``.

    Quiet speech in a quiet room is otherwise quantised into a handful of
    PCM16 levels. Normalising does not remove background noise, but it lets the
    ASR use the levels it was trained on.
    """
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 1e-4:
        return audio
    return np.clip(audio * (target / peak), -1.0, 1.0).astype(np.float32)


# --------------------------------------------------------------- voice gate


def rms_db(samples: np.ndarray) -> float:
    """RMS level of a block in dBFS (0 dB = full scale)."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return -90.0
    rms = float(np.sqrt(np.mean(audio**2)))
    return 20.0 * math.log10(max(rms, DB_FLOOR))


def noise_floor_db(
    samples: np.ndarray,
    block: int = 1600,
    percentile: float = 10.0,
) -> float:
    """Estimate the room noise from the quiet blocks of a recording.

    A 100 ms block grid and the 10th percentile work well for a 2–3 s
    utterance: the speech occupies the middle, the first/last blocks are the
    room. Do not use the mean, a long utterance would pull it towards speech.
    """
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size < block:
        return rms_db(audio)
    count = audio.size // block
    frames = audio[: count * block].reshape(count, block)
    levels = np.sqrt(np.mean(frames**2, axis=1))
    return 20.0 * math.log10(max(float(np.percentile(levels, percentile)), DB_FLOOR))


def estimate_distance_m(
    level_db: float,
    reference_db: float,
    reference_distance_m: float,
) -> float:
    """Inverse-square distance estimate from a level relative to a reference.

    This is a loudness proxy, not a range sensor: a quiet voice close by and a
    loud voice farther away can measure the same. Calibrate the reference with
    the user's own normal voice (Settings → Use my last voice level).
    """
    reference_distance_m = max(0.1, float(reference_distance_m))
    drop_db = float(reference_db) - float(level_db)
    return reference_distance_m * (10.0 ** (drop_db / 20.0))


def voice_is_near(
    level_db: float,
    noise_db: float,
    reference_db: float,
    reference_distance_m: float,
    max_distance_m: float,
    min_snr_db: float = 3.0,
) -> tuple[bool, float]:
    """Whether an utterance is close/loud enough to answer hands-free.

    Two independent tests must pass:

    * the inverse-square distance estimate is within ``max_distance_m``;
    * the utterance is at least ``min_snr_db`` above the measured room noise.

    The second test rejects a quiet utterance in a loud room even when the
    level alone would look acceptable.
    """
    distance = estimate_distance_m(level_db, reference_db, reference_distance_m)
    snr = float(level_db) - float(noise_db)
    return (distance <= float(max_distance_m) and snr >= float(min_snr_db)), distance
