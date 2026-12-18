# Author: David Li, SISHK

"""TinyHAR-style vertical-motion classifier over ONNX.

Expected bundle in ``src/assets/models/tinyhar/``:

    model.onnx     input  (1, C, T) float32, output (1, num_classes)
    labels.json    ["still", "walk", "stairs_up", "stairs_down", "lift", ...]
    config.json    {"window": 100, "channels": 7, "mean": [...], "std": [...]}

The model is optional. Without it the app uses the deterministic rule-based
classifier in ``domain.motion``; a missing/broken bundle degrades, never
crashes. Training/export is dev-only: ``tools/train_vertical_motion.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from adapters.paths import model_path
from domain.motion import (
    MotionClassifier,
    MotionPrediction,
    MotionWindow,
    RuleBasedMotionClassifier,
    VerticalMotion,
)

MODEL_NAME = "tinyhar"
DEFAULT_WINDOW = 100
DEFAULT_CHANNELS = 7

_LABEL_ALIASES = {
    "still": VerticalMotion.STILL,
    "standing": VerticalMotion.STILL,
    "walk": VerticalMotion.WALK,
    "walking": VerticalMotion.WALK,
    "stairs_up": VerticalMotion.STAIRS_UP,
    "upstairs": VerticalMotion.STAIRS_UP,
    "stairs_down": VerticalMotion.STAIRS_DOWN,
    "downstairs": VerticalMotion.STAIRS_DOWN,
    "lift": VerticalMotion.LIFT,
    "elevator": VerticalMotion.LIFT,
    "escalator": VerticalMotion.ESCALATOR,
    "unknown": VerticalMotion.UNKNOWN,
}


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _fit_length(channel: list[float], length: int) -> np.ndarray:
    if not channel:
        return np.zeros(length, dtype=np.float32)
    values = np.asarray(channel, dtype=np.float32)
    if values.size == length:
        return values
    source = np.linspace(0.0, 1.0, values.size)
    target = np.linspace(0.0, 1.0, length)
    return np.interp(target, source, values).astype(np.float32)


class TinyHarOnnx:
    name = MODEL_NAME

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory) if directory else model_path(MODEL_NAME)
        self._session: ort.InferenceSession | None = None
        self._labels: list[str] = []
        self._window = DEFAULT_WINDOW
        self._channels = DEFAULT_CHANNELS
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._error: str | None = None

    @property
    def error(self) -> str | None:
        if self._error:
            return self._error
        missing = [
            name
            for name in ("model.onnx", "labels.json")
            if not (self.directory / name).is_file()
        ]
        if missing:
            return (
                f"TinyHAR bundle incomplete under {self.directory}: "
                + ", ".join(missing)
            )
        return None

    def available(self) -> bool:
        return self.error is None

    def load(self) -> None:
        if self._session is not None:
            return
        if self.error:
            raise RuntimeError(self.error)
        config_path = self.directory / "config.json"
        config = {}
        if config_path.is_file():
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                config = {}
        self._window = int(config.get("window", DEFAULT_WINDOW))
        self._channels = int(config.get("channels", DEFAULT_CHANNELS))
        mean = config.get("mean")
        std = config.get("std")
        if isinstance(mean, list) and mean:
            self._mean = np.asarray(mean, dtype=np.float32)
        if isinstance(std, list) and std:
            self._std = np.maximum(np.asarray(std, dtype=np.float32), 1e-6)
        try:
            self._labels = [
                str(label)
                for label in json.loads(
                    (self.directory / "labels.json").read_text(encoding="utf-8")
                )
            ]
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"TinyHAR labels are unreadable: {exc}") from exc
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = max(1, min(2, __import__("os").cpu_count() or 1))
        self._session = ort.InferenceSession(
            str(self.directory / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def classify(self, window: MotionWindow) -> MotionPrediction:
        try:
            self.load()
        except Exception as exc:
            self._error = str(exc)
            return MotionPrediction(VerticalMotion.UNKNOWN, 0.0, self.name)
        assert self._session is not None
        channels = window.channels()[: self._channels]
        if len(channels) < self._channels:
            channels += [[0.0] * len(window.samples)] * (
                self._channels - len(channels)
            )
        matrix = np.stack(
            [_fit_length(channel, self._window) for channel in channels]
        )
        if self._mean is not None and self._mean.size == matrix.shape[0]:
            matrix = (matrix - self._mean[:, None]) / (
                self._std[:, None] if self._std is not None else 1.0
            )
        else:
            # Per-window standardisation keeps a phone in a pocket usable even
            # when the training set was recorded with a different scale.
            mean = matrix.mean(axis=1, keepdims=True)
            std = matrix.std(axis=1, keepdims=True) + 1e-5
            matrix = (matrix - mean) / std
        tensor = matrix[np.newaxis, ...].astype(np.float32)
        try:
            output = self._session.run(None, {self._session.get_inputs()[0].name: tensor})[0]
        except Exception as exc:
            self._error = str(exc)
            return MotionPrediction(VerticalMotion.UNKNOWN, 0.0, self.name)
        values = np.asarray(output, dtype=np.float32).reshape(-1)
        if values.size == 0:
            return MotionPrediction(VerticalMotion.UNKNOWN, 0.0, self.name)
        probabilities = _softmax(values)
        index = int(np.argmax(probabilities))
        label = self._labels[index] if index < len(self._labels) else "unknown"
        motion = _LABEL_ALIASES.get(label.lower(), VerticalMotion.UNKNOWN)
        confidence = float(probabilities[index])
        return MotionPrediction(motion, confidence, self.name)


class UnavailableMotionClassifier:
    name = "unavailable"

    def __init__(self, error: str) -> None:
        self.error = error

    def classify(self, window: MotionWindow) -> MotionPrediction:
        return MotionPrediction(VerticalMotion.UNKNOWN, 0.0, self.name)


def create_motion_classifier(name: str = "auto") -> MotionClassifier:
    """``auto`` uses TinyHAR when present, otherwise the rule-based fallback."""
    requested = (name or "auto").strip().lower()
    if requested in {"auto", MODEL_NAME}:
        tinyhar = TinyHarOnnx()
        if tinyhar.available():
            return tinyhar
        if requested == MODEL_NAME:
            return UnavailableMotionClassifier(tinyhar.error or "TinyHAR is missing.")
    if requested in {"rule", "rules", "auto"}:
        return RuleBasedMotionClassifier()
    return UnavailableMotionClassifier(f"Unknown motion classifier: {name}")
