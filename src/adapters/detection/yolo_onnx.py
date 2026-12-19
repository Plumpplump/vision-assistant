# Author: David Li, SISHK

"""YOLO26n ONNX detector over all 80 COCO classes.

YOLO26 is the end-to-end NMS-free detector used by the app. The Hugging Face
export (``onnx-community/yolo26n-ONNX``) takes one RGB 640x640 tensor in the
0..1 range and returns two tensors:

* ``logits``     — ``[batch, 300, 80]`` class logits (apply sigmoid);
* ``pred_boxes`` — ``[batch, 300, 4]`` normalised ``cx, cy, w, h`` relative to
  the 640x640 letterboxed input.

The letterbox inverse maps the boxes back to original frame pixels so hazard
distances and "where is X" answers keep the same geometry as before.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from adapters.paths import model_path
from domain.types import Box, Detection

MODEL_NAME = "yolo26n"
MODEL_FILE = "yolo26n.onnx"
INPUT_SIZE = 640
DEFAULT_CONFIDENCE = 0.45
DEFAULT_IOU = 0.45
PAD_VALUE = 114
MAX_DETECTIONS = 40

# Household / navigation classes. Anything else (kites, zebras) is noise for a
# walking assistant; pass allowed=None to keep all 80.
DEFAULT_ALLOWED: frozenset[str] = frozenset(
    {
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "train",
        "truck",
        "chair",
        "couch",
        "dining table",
        "bed",
        "toilet",
        "sink",
        "refrigerator",
        "oven",
        "microwave",
        "tv",
        "laptop",
        "keyboard",
        "cell phone",
        "book",
        "clock",
        "vase",
        "scissors",
        "bottle",
        "cup",
        "bowl",
        "fork",
        "knife",
        "spoon",
        "backpack",
        "handbag",
        "suitcase",
        "potted plant",
        "teddy bear",
        "wine glass",
        "umbrella",
        "dog",
        "cat",
        "traffic light",
        "toothbrush",
        "sports ball",
        "skateboard",
    }
)


def find_model_path() -> Path | None:
    override = os.getenv("VISIONASSIST_YOLO_MODEL")
    candidates = [Path(override)] if override else []
    candidates.append(model_path(MODEL_NAME, MODEL_FILE))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_labels(model_file: Path) -> dict[int, str]:
    config = model_file.with_name("config.json")
    if not config.is_file():
        return {}
    try:
        raw = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    id2label = raw.get("id2label", raw)
    labels: dict[int, str] = {}
    for key, value in id2label.items():
        try:
            labels[int(key)] = str(value)
        except (TypeError, ValueError):
            continue
    return labels


def letterbox(
    image: np.ndarray, size: int = INPUT_SIZE
) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect, pad to a square. Returns canvas, scale, pad_x, pad_y."""
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), PAD_VALUE, np.uint8)
    pad_x = (size - new_width) // 2
    pad_y = (size - new_height) // 2
    canvas[pad_y : pad_y + new_height, pad_x : pad_x + new_width] = resized
    return canvas, scale, pad_x, pad_y


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = DEFAULT_IOU) -> list[int]:
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[current] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


def _box_iou(first: Box, second: Box) -> float:
    x1 = max(first.x1, second.x1)
    y1 = max(first.y1, second.y1)
    x2 = min(first.x2, second.x2)
    y2 = min(first.y2, second.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = first.width * first.height + second.width * second.height - inter
    return inter / union if union > 0 else 0.0


def _containment(first: Box, second: Box) -> float:
    """Intersection divided by the smaller box (duplicate partial tile boxes)."""
    x1 = max(first.x1, second.x1)
    y1 = max(first.y1, second.y1)
    x2 = min(first.x2, second.x2)
    y2 = min(first.y2, second.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    smaller = min(first.width * first.height, second.width * second.height)
    return inter / smaller if smaller > 0 else 0.0


def merge_detections(
    detections: list[Detection],
    *,
    iou_threshold: float = DEFAULT_IOU,
    containment_threshold: float = 0.65,
    max_detections: int = MAX_DETECTIONS,
) -> list[Detection]:
    """Class-wise NMS over detections from overlapping tiles/crops.

    A box clipped by a tile edge can overlap the full box from the neighbouring
    tile with a low IoU, so a containment ratio suppresses those duplicates too.
    """
    ordered = sorted(detections, key=lambda detection: detection.score, reverse=True)
    kept: list[Detection] = []
    for candidate in ordered:
        duplicate = False
        for existing in kept:
            if existing.label != candidate.label:
                continue
            if (
                _box_iou(existing.box, candidate.box) >= iou_threshold
                or _containment(existing.box, candidate.box)
                >= containment_threshold
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept[:max_detections]


def tile_spans(length: int, count: int, overlap: float = 0.2) -> list[tuple[int, int]]:
    """Evenly spaced overlapping spans covering ``range(length)``."""
    if count <= 1 or length <= 1:
        return [(0, max(0, length))]
    overlap = max(0.0, min(0.45, float(overlap)))
    denominator = count - (count - 1) * overlap
    tile = int(round(length / denominator)) if denominator > 0 else length
    tile = max(1, min(length, tile))
    max_start = length - tile
    return [
        (
            int(round(index * max_start / (count - 1))),
            int(round(index * max_start / (count - 1))) + tile,
        )
        for index in range(count)
    ]


def decode_yolo26(
    logits: np.ndarray,
    boxes: np.ndarray,
    *,
    input_size: int = INPUT_SIZE,
    scale: float = 1.0,
    pad_x: int = 0,
    pad_y: int = 0,
    frame_width: int,
    frame_height: int,
    labels: dict[int, str],
    allowed: frozenset[str] | None,
    confidence: float,
    iou: float,
) -> list[Detection]:
    """Decode one YOLO26 output pair ([300, 80], [300, 4]) into detections."""
    logits = np.asarray(logits, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)
    if logits.ndim != 2 or boxes.ndim != 2 or logits.shape[0] != boxes.shape[0]:
        return []
    scores = _sigmoid(logits)
    best_class = scores.argmax(axis=1)
    best_score = scores[np.arange(scores.shape[0]), best_class]
    # Ignore malformed rows (NaN/inf or boxes far outside the normalised
    # 0..1 cx,cy,w,h range); a blank frame can otherwise produce huge boxes
    # that overflow area/NMS maths.
    sane = np.isfinite(logits).all(axis=1) & np.isfinite(boxes).all(axis=1)
    sane &= (boxes[:, 2] > 1e-4) & (boxes[:, 3] > 1e-4)
    sane &= (boxes[:, 2] <= 1.5) & (boxes[:, 3] <= 1.5)
    sane &= (boxes[:, 0] >= -0.5) & (boxes[:, 0] <= 1.5)
    sane &= (boxes[:, 1] >= -0.5) & (boxes[:, 1] <= 1.5)
    mask = (best_score >= confidence) & sane
    if not mask.any():
        return []

    raw = boxes[mask]
    class_ids = best_class[mask]
    kept_scores = best_score[mask]

    # pred_boxes are normalised cx, cy, w, h on the letterboxed input.
    cx = raw[:, 0] * input_size
    cy = raw[:, 1] * input_size
    bw = raw[:, 2] * input_size
    bh = raw[:, 3] * input_size
    xyxy = np.empty((raw.shape[0], 4), dtype=np.float32)
    xyxy[:, 0] = (cx - bw / 2.0 - pad_x) / scale
    xyxy[:, 1] = (cy - bh / 2.0 - pad_y) / scale
    xyxy[:, 2] = (cx + bw / 2.0 - pad_x) / scale
    xyxy[:, 3] = (cy + bh / 2.0 - pad_y) / scale

    detections: list[Detection] = []
    for class_id in np.unique(class_ids):
        indices = np.where(class_ids == class_id)[0]
        label = labels.get(int(class_id), f"class {int(class_id)}")
        if allowed is not None and label not in allowed:
            continue
        class_boxes = xyxy[indices]
        class_scores = kept_scores[indices]
        for keep in nms(class_boxes, class_scores, iou):
            position = indices[keep]
            box = Box(
                x1=float(xyxy[position, 0]),
                y1=float(xyxy[position, 1]),
                x2=float(xyxy[position, 2]),
                y2=float(xyxy[position, 3]),
                score=float(kept_scores[position]),
            ).clipped(frame_width, frame_height)
            if box.width > 1 and box.height > 1:
                detections.append(
                    Detection(
                        box=box,
                        label=label,
                        score=float(kept_scores[position]),
                    )
                )

    detections.sort(key=lambda detection: detection.score, reverse=True)
    return detections[:MAX_DETECTIONS]


class YoloDetector:
    name = MODEL_NAME

    def __init__(
        self,
        model_file: str | Path | None = None,
        input_size: int = INPUT_SIZE,
        confidence: float = DEFAULT_CONFIDENCE,
        iou: float = DEFAULT_IOU,
        allowed: frozenset[str] | None = DEFAULT_ALLOWED,
    ) -> None:
        self.model_path = Path(model_file) if model_file else find_model_path()
        self.input_size = input_size
        self.confidence = confidence
        self.iou = iou
        self.allowed = allowed
        self.labels: dict[int, str] = (
            load_labels(self.model_path) if self.model_path else {}
        )
        self._session: ort.InferenceSession | None = None
        self._input_name = "pixel_values"

    @property
    def error(self) -> str | None:
        if self.model_path is None:
            return (
                "YOLO26n model not found. Expected "
                "src/assets/models/yolo26n/yolo26n.onnx or VISIONASSIST_YOLO_MODEL."
            )
        return None

    def load(self) -> None:
        if self._session is not None:
            return
        if self.model_path is None:
            raise RuntimeError(self.error)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

    def _infer(
        self,
        image: np.ndarray,
        confidence: float,
        allowed: frozenset[str] | None,
    ) -> list[Detection]:
        """Run the detector on one image/crop and decode in its own pixels."""
        if self._session is None:  # pragma: no cover - load() raises
            return []
        height, width = image.shape[:2]
        canvas, scale, pad_x, pad_y = letterbox(image, self.input_size)
        blob = canvas[:, :, ::-1].transpose(2, 0, 1)[np.newaxis, ...]
        blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0
        outputs = self._session.run(None, {self._input_name: blob})
        if len(outputs) < 2:
            raise RuntimeError("YOLO26 export must return logits and pred_boxes")
        logits, boxes = outputs[0][0], outputs[1][0]
        return decode_yolo26(
            logits,
            boxes,
            input_size=self.input_size,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            frame_width=width,
            frame_height=height,
            labels=self.labels,
            allowed=allowed,
            confidence=confidence,
            iou=self.iou,
        )

    def detect(self, image: np.ndarray) -> list[Detection]:
        self.load()
        if self._session is None:  # pragma: no cover - load() raises
            return []
        return self._infer(image, self.confidence, self.allowed)

    def detect_tiled(
        self,
        image: np.ndarray,
        *,
        grid: tuple[int, int] | None = None,
        overlap: float = 0.2,
        confidence: float | None = None,
        allowed: frozenset[str] | None = None,
    ) -> list[Detection]:
        """Zoomed pass for small/far objects, mapped back to frame pixels.

        Each overlapping tile is letterboxed to the same 640 input, so a small
        cup on a far table occupies several times more pixels than it does in
        the whole-frame pass. Only run this on request: it is ~4-9 detector
        passes, used for locate/count/scene questions and never every frame.
        """
        self.load()
        if self._session is None:  # pragma: no cover - load() raises
            return []
        height, width = image.shape[:2]
        if grid is None:
            if width >= height:
                grid = (3, 2) if width / max(1, height) >= 1.15 else (2, 2)
            else:
                grid = (2, 3) if height / max(1, width) >= 1.15 else (2, 2)
        columns, rows = max(1, int(grid[0])), max(1, int(grid[1]))
        if columns * rows <= 1:
            return self._infer(
                image,
                self.confidence if confidence is None else confidence,
                self.allowed if allowed is None else allowed,
            )
        fine_confidence = (
            max(0.18, self.confidence * 0.65) if confidence is None else confidence
        )
        labels_allowed = self.allowed if allowed is None else allowed
        collected: list[Detection] = []
        for y0, y1 in tile_spans(height, rows, overlap):
            for x0, x1 in tile_spans(width, columns, overlap):
                crop = image[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                for detection in self._infer(crop, fine_confidence, labels_allowed):
                    box = detection.box
                    shifted = Box(
                        x1=box.x1 + x0,
                        y1=box.y1 + y0,
                        x2=box.x2 + x0,
                        y2=box.y2 + y0,
                        score=box.score,
                    ).clipped(width, height)
                    if shifted.width > 1 and shifted.height > 1:
                        collected.append(
                            Detection(
                                box=shifted,
                                label=detection.label,
                                score=detection.score,
                            )
                        )
        return merge_detections(collected, iou_threshold=self.iou)
