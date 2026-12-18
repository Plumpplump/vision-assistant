# Author: David Li, SISHK

"""SegFormer-B0 (ADE20K) surface adapter.

The segmentation is summarised as the label shares in the lower-centre band,
then handed to :func:`domain.segmentation.classify_surface`. It is a coarse
context hint for "is this a road or a pavement?", not a walkable-path detector.
"""

from __future__ import annotations

import json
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
from domain.segmentation import SurfaceReading, classify_surface

MODEL_NAME = "segformer"
MODEL_FILE = "model_quantized.onnx"
CONFIG_FILE = "config.json"
INPUT_SIZE = 512
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
# Lower band only: the next few steps, not the skyline.
BOTTOM_FROM = 0.55
CENTRE_X = (0.15, 0.85)


class SegFormerSurface:
    name = "segformer-b0-surface"

    def __init__(self, model_file: str | Path | None = None, threads: int = 1) -> None:
        self.model_file = (
            Path(model_file)
            if model_file is not None
            else model_path(MODEL_NAME, MODEL_FILE)
        )
        self._threads = max(1, int(threads))
        self._session: ort.InferenceSession | None = None
        self._input_name = "pixel_values"
        self._error: str | None = None
        self._labels = _load_labels()
        self._lock = threading.Lock()

    @property
    def error(self) -> str | None:
        if self._error:
            return self._error
        if ort is None:
            return f"onnxruntime unavailable: {_ORT_IMPORT_ERROR}"
        if not self.model_file.is_file():
            return f"SegFormer model missing: {self.model_file}"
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
            output = self._session.get_outputs()[0].shape
            count = output[1] if len(output) > 1 and isinstance(output[1], int) else 0
            if count and len(self._labels) != count:
                # Config and model disagree: use the model's class count with
                # generic names rather than a shifted label map.
                self._labels = [f"class {index}" for index in range(count)]

    def shares(self, image: np.ndarray) -> dict[str, float]:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return {}
        self.load()
        assert self._session is not None
        resized = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None]
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        with self._lock:
            logits = self._session.run(None, {self._input_name: tensor})[0]
        prediction = np.asarray(logits, dtype=np.float32)[0].argmax(axis=0)
        height, width = prediction.shape
        y1 = int(height * BOTTOM_FROM)
        x1 = int(width * CENTRE_X[0])
        x2 = int(width * CENTRE_X[1])
        band = prediction[y1:height, x1:x2]
        if band.size == 0:
            return {}
        values, counts = np.unique(band, return_counts=True)
        total = float(band.size)
        shares: dict[str, float] = {}
        for value, count in zip(values, counts):
            index = int(value)
            label = (
                self._labels[index]
                if 0 <= index < len(self._labels)
                else f"class {index}"
            )
            shares[label] = shares.get(label, 0.0) + float(count) / total
        return shares

    def analyze(self, image: np.ndarray) -> SurfaceReading:
        return classify_surface(self.shares(image))


class UnavailableSurface:
    name = "surface-unavailable"

    def __init__(self, reason: str) -> None:
        self._reason = reason

    @property
    def error(self) -> str | None:
        return self._reason

    def available(self) -> bool:
        return False

    def load(self) -> None:
        raise RuntimeError(self._reason)

    def shares(self, image):
        return {}

    def analyze(self, image) -> SurfaceReading:
        return SurfaceReading("unknown", 0.0, self._reason)


def _load_labels() -> list[str]:
    try:
        config = json.loads(model_path(MODEL_NAME, CONFIG_FILE).read_text())
        id2label = config.get("id2label", {})
        return [
            str(id2label[str(index)])
            for index in range(len(id2label))
        ]
    except Exception:
        return []


def create_surface_segmenter() -> SegFormerSurface | UnavailableSurface:
    segmenter = SegFormerSurface()
    if segmenter.available():
        return segmenter
    return UnavailableSurface(segmenter.error or "Surface segmentation is unavailable.")
