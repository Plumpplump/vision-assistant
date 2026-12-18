# Author: David Li, SISHK

"""Depth Anything V2 Small ONNX adapter.

Relative depth only: larger values are closer. The app uses the lower-centre
profile for step/edge cues, not for metric distance. Distance stays with the
ground-plane camera model.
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

MODEL_NAME = "depth-anything-v2-small"
MODEL_FILE = "model_quantized.onnx"
TARGET_SIZE = 518
MULTIPLE_OF = 14
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


class DepthAnything:
    name = "depth-anything-v2-small"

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
        self._lock = threading.Lock()

    @property
    def error(self) -> str | None:
        if self._error:
            return self._error
        if ort is None:
            return f"onnxruntime unavailable: {_ORT_IMPORT_ERROR}"
        if not self.model_file.is_file():
            return f"Depth Anything model missing: {self.model_file}"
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

    def estimate(self, image: np.ndarray) -> np.ndarray | None:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return None
        self.load()
        assert self._session is not None
        height, width = image.shape[:2]
        scale = TARGET_SIZE / float(min(height, width))
        new_h = max(MULTIPLE_OF, int(round(height * scale / MULTIPLE_OF)) * MULTIPLE_OF)
        new_w = max(MULTIPLE_OF, int(round(width * scale / MULTIPLE_OF)) * MULTIPLE_OF)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None]
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        with self._lock:
            output = self._session.run(
                None, {self._input_name: tensor}
            )[0]
        depth = np.asarray(output, dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[0]
        return depth


class UnavailableDepth:
    name = "depth-unavailable"

    def __init__(self, reason: str) -> None:
        self._reason = reason

    @property
    def error(self) -> str | None:
        return self._reason

    def available(self) -> bool:
        return False

    def load(self) -> None:
        raise RuntimeError(self._reason)

    def estimate(self, image):
        return None


def create_depth_estimator() -> DepthAnything | UnavailableDepth:
    estimator = DepthAnything()
    if estimator.available():
        return estimator
    return UnavailableDepth(estimator.error or "Depth is unavailable.")
