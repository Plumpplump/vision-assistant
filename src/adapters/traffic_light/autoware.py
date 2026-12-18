# Author: David Li, SISHK

"""Pedestrian traffic-light classifier (Autoware MobileNetV2, ONNX).

The app only ever reports what the lamp *looks like*. It never says "safe to
cross": the light can be green while a turning car or a tram is still moving,
so the spoken answer always keeps the user's own check in charge.

Input is one YOLO ``traffic light`` crop, resized to 224x224 RGB in the
0..255 range and normalised with ImageNet statistics, matching the export.
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception as exc:  # pragma: no cover - optional dependency
    ort = None
    _ORT_IMPORT_ERROR = str(exc)
else:
    _ORT_IMPORT_ERROR = ""

from adapters.paths import model_path
from domain.traffic_light import (
    LightState,
    TrafficLightReading,
    classify_logits,
)

MODEL_NAME = "traffic-light"
MODEL_FILE = "ped_traffic_light.onnx"
LABEL_FILE = "lamp_labels_ped.txt"
INPUT_SIZE = 224
MEAN = np.asarray([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.asarray([58.395, 57.12, 57.375], dtype=np.float32)
FALLBACK_LABELS = ["red", "green", "unknown"]


class PedestrianTrafficLight:
    name = "autoware-pedestrian-light"

    def __init__(self, model_file: str | Path | None = None, threads: int = 1) -> None:
        self.model_file = (
            Path(model_file)
            if model_file is not None
            else model_path(MODEL_NAME, MODEL_FILE)
        )
        self._threads = max(1, int(threads))
        self._session: ort.InferenceSession | None = None
        self._input_name = "input"
        self._error: str | None = None
        self._labels = _load_labels()
        self._lock = threading.Lock()

    @property
    def labels(self) -> list[str]:
        return list(self._labels)

    @property
    def error(self) -> str | None:
        if self._error:
            return self._error
        if ort is None:
            return f"onnxruntime unavailable: {_ORT_IMPORT_ERROR}"
        if not self.model_file.is_file():
            return f"Traffic-light model missing: {self.model_file}"
        return None

    def available(self) -> bool:
        return self.error is None

    def load(self) -> None:
        with self._lock:
            if self._session is not None:
                return
            if self.error:
                raise RuntimeError(self.error)
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = self._threads
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(self.model_file),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name

    def classify(self, crop: np.ndarray) -> TrafficLightReading:
        """Classify one traffic-light crop (BGR)."""
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
            return _unknown("empty crop")
        self.load()
        assert self._session is not None
        height, width = crop.shape[:2]
        if height < 2 or width < 2:
            return _unknown("crop is too small")
        resized = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        tensor = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None]
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        with self._lock:
            output = self._session.run(None, {self._input_name: tensor})[0]
        values = np.asarray(output, dtype=np.float32).reshape(-1)
        return classify_logits(values.tolist(), self._labels)


class UnavailableTrafficLight:
    name = "traffic-light-unavailable"

    def __init__(self, reason: str) -> None:
        self._reason = reason

    @property
    def labels(self) -> list[str]:
        return list(FALLBACK_LABELS)

    @property
    def error(self) -> str | None:
        return self._reason

    def available(self) -> bool:
        return False

    def load(self) -> None:
        raise RuntimeError(self._reason)

    def classify(self, crop) -> TrafficLightReading:
        return _unknown(self._reason)


def _unknown(reason: str) -> TrafficLightReading:
    return TrafficLightReading(LightState.UNKNOWN, 0.0, "unknown", reason)


def _load_labels() -> list[str]:
    try:
        path = model_path(MODEL_NAME, LABEL_FILE)
        labels = [
            line.strip() for line in path.read_text().splitlines() if line.strip()
        ]
    except Exception:
        return list(FALLBACK_LABELS)
    return labels or list(FALLBACK_LABELS)


def create_traffic_light_classifier() -> (
    PedestrianTrafficLight | UnavailableTrafficLight
):
    classifier = PedestrianTrafficLight()
    if classifier.available():
        return classifier
    return UnavailableTrafficLight(classifier.error or "Traffic light is unavailable.")
