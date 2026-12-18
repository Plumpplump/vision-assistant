# Author: David Li, SISHK

"""MoveNet SinglePose Lightning adapter.

The model is a tiny 192x192 int8 ONNX graph: input ``int32 [1,192,192,3]``
(RGB, 0-255), output ``[1,1,17,3]`` with (y, x, score). It runs on the person
crop from YOLO, not the whole frame, so multiple people stay independent.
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
from domain.pose import Pose
from domain.types import Box

MODEL_NAME = "movenet"
INPUT_SIZE = 192
CROP_PADDING = 0.15


class MoveNetPose:
    name = "movenet-singlepose-lightning"

    def __init__(self, model_file: str | Path | None = None, threads: int = 1) -> None:
        self.model_file = (
            Path(model_file)
            if model_file is not None
            else model_path(MODEL_NAME, "model.onnx")
        )
        self._threads = max(1, int(threads))
        self._session: ort.InferenceSession | None = None
        self._input_name = "input"
        self._input_dtype = np.int32
        self._error: str | None = None
        self._lock = threading.Lock()

    @property
    def error(self) -> str | None:
        if self._error:
            return self._error
        if ort is None:
            return f"onnxruntime unavailable: {_ORT_IMPORT_ERROR}"
        if not self.model_file.is_file():
            return f"MoveNet model missing: {self.model_file}"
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
            spec = self._session.get_inputs()[0]
            self._input_name = spec.name
            self._input_dtype = (
                np.int32 if "int32" in spec.type else np.float32
            )

    @staticmethod
    def _crop(image: np.ndarray, box: Box | None) -> np.ndarray:
        if box is None:
            return image
        height, width = image.shape[:2]
        pad_x = max(4.0, box.width * CROP_PADDING)
        pad_y = max(4.0, box.height * CROP_PADDING)
        x1 = max(0, int(box.x1 - pad_x))
        y1 = max(0, int(box.y1 - pad_y))
        x2 = min(width, int(box.x2 + pad_x))
        y2 = min(height, int(box.y2 + pad_y))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return image
        return image[y1:y2, x1:x2]

    def estimate(self, image: np.ndarray, box: Box | None = None) -> Pose | None:
        """Estimate one person pose inside ``box`` (or the whole frame)."""
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return None
        self.load()
        assert self._session is not None
        crop = self._crop(image, box)
        if crop.size == 0:
            return None
        if crop.ndim == 2:
            crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        resized = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb, dtype=self._input_dtype)[None, ...]
        with self._lock:
            output = self._session.run(
                None, {self._input_name: tensor}
            )[0]
        return Pose.from_array(output)


class UnavailablePose:
    name = "movenet-unavailable"

    def __init__(self, reason: str) -> None:
        self._reason = reason

    @property
    def error(self) -> str | None:
        return self._reason

    def available(self) -> bool:
        return False

    def load(self) -> None:
        raise RuntimeError(self._reason)

    def estimate(self, image, box=None) -> Pose | None:
        return None


def create_pose_estimator() -> MoveNetPose | UnavailablePose:
    estimator = MoveNetPose()
    if estimator.available():
        return estimator
    return UnavailablePose(estimator.error or "MoveNet is unavailable.")
