# Author: David Li, SISHK

"""Open-vocabulary search with MobileCLIP2-S2 ONNX.

Two static towers (image + text), no generation: embed the query text once,
then score frames with a cosine similarity. This is what lets "find my keys"
work for objects YOLO's 80 COCO classes do not contain.

Bundle: MobileCLIP2-S2 (``AX1Y2JP/MobileCLIP2-S2-ONNX`` fp16 export, ~198 MB:
image tower + text tower + tokenizer). S2 is about one third the size of the
retired MobileCLIP2-B bundle and faster on CPU, while staying aligned with the
COCO detector and the sign prompts. Images are resized shortest-edge 256 and center-cropped
to 256x256, matching the model's preprocessor config.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from adapters.paths import model_path
from domain.lexicon import clip_prompts

MODEL_NAME = "mobileclip2-s2"
CONTEXT_LENGTH = 77
PAD_ID = 0
DEFAULT_THRESHOLD = 0.22
DEFAULT_IMAGE_SIZE = 256

PROMPTS = (
    "a photo of a {target}",
    "a {target}",
    "the {target}",
    "a close-up photo of a {target}",
)


class ClipError(Exception):
    pass


def _preprocess(image: np.ndarray | bytes, size: int = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    if isinstance(image, bytes):
        decoded = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ClipError("could not decode image bytes")
        image = decoded
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    height, width = image.shape[:2]
    scale = size / min(height, width)
    resized = cv2.resize(
        image,
        (max(size, int(round(width * scale))), max(size, int(round(height * scale)))),
        interpolation=cv2.INTER_LINEAR,
    )
    top = (resized.shape[0] - size) // 2
    left = (resized.shape[1] - size) // 2
    crop = resized[top : top + size, left : left + size]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))[np.newaxis, ...]


class ClipSearch:
    name = MODEL_NAME

    def __init__(
        self,
        directory: str | Path | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        threads: int | None = None,
    ) -> None:
        self.directory = Path(directory) if directory else model_path(MODEL_NAME)
        self.threshold = threshold
        self._threads = threads
        self._image: ort.InferenceSession | None = None
        self._text: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._lock = threading.Lock()
        self._text_cache: dict[str, np.ndarray] = {}
        self.image_size = self._configured_image_size()
        self._pad_id = self._configured_pad_id()

    @property
    def error(self) -> str | None:
        required = ("image.onnx", "text.onnx", "tokenizer.json")
        missing = [name for name in required if not (self.directory / name).is_file()]
        if missing:
            return (
                f"MobileCLIP2-S2 bundle incomplete under {self.directory}: "
                + ", ".join(missing)
            )
        return None

    def available(self) -> bool:
        return self.error is None

    def _configured_image_size(self) -> int:
        config = self.directory / "preprocessor_config.json"
        if config.is_file():
            try:
                raw = json.loads(config.read_text(encoding="utf-8"))
                crop = raw.get("crop_size") or {}
                size = crop.get("height") or crop.get("width")
                if isinstance(size, int) and size > 0:
                    return size
                shortest = (raw.get("size") or {}).get("shortest_edge")
                if isinstance(shortest, int) and shortest > 0:
                    return shortest
            except (OSError, json.JSONDecodeError):
                pass
        return DEFAULT_IMAGE_SIZE

    def _configured_pad_id(self) -> int:
        for name in ("model_config.json", "open_clip_config.json"):
            config = self.directory / name
            if not config.is_file():
                continue
            try:
                raw = json.loads(config.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            pad = raw.get("pad_id")
            if isinstance(pad, int):
                return pad
        return PAD_ID

    def load(self) -> None:
        with self._lock:
            if self._image is not None:
                return
            if self.error:
                raise ClipError(self.error)
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = self._threads or max(
                1, min(4, os.cpu_count() or 1)
            )
            options.enable_cpu_mem_arena = False
            self._image = ort.InferenceSession(
                str(self.directory / "image.onnx"),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._text = ort.InferenceSession(
                str(self.directory / "text.onnx"),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            self._tokenizer = Tokenizer.from_file(str(self.directory / "tokenizer.json"))
            # Trust the static input shape if the export differs from config.
            shape = self._image.get_inputs()[0].shape
            if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0:
                self.image_size = int(shape[2])

    def _text_ids(self, prompt: str) -> np.ndarray:
        assert self._tokenizer is not None
        encoded = self._tokenizer.encode(prompt).ids
        if len(encoded) >= CONTEXT_LENGTH:
            ids = encoded[:CONTEXT_LENGTH]
        else:
            ids = encoded + [self._pad_id] * (CONTEXT_LENGTH - len(encoded))
        return np.array([ids], dtype=np.int64)

    def _run(self, which: str, feed: dict[str, np.ndarray]) -> np.ndarray:
        """Run one tower, recovering from an occasional all-zero ORT output."""
        session = self._image if which == "image" else self._text
        assert session is not None
        filename = "image.onnx" if which == "image" else "text.onnx"
        output = np.asarray(session.run(None, feed)[0])
        if output.size and np.isfinite(output).all() and float(np.max(np.abs(output))) > 1e-8:
            return output
        # ONNX Runtime occasionally returns a zero vector when several CPU
        # sessions coexist (seen in the full test suite). Rebuild a fresh
        # session and retry once before giving up.
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.intra_op_num_threads = self._threads or 1
        options.enable_cpu_mem_arena = False
        session = ort.InferenceSession(
            str(self.directory / filename),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        if which == "image":
            self._image = session
        else:
            self._text = session
        output = np.asarray(session.run(None, feed)[0])
        if output.size and np.isfinite(output).all() and float(np.max(np.abs(output))) > 1e-8:
            return output
        # Last resort: return the array; the caller's norm guard handles it.
        return output

    def embed_text(self, target: str) -> np.ndarray:
        """Average of a few prompt templates, L2-normalised."""
        key = target.strip().lower()
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        prompts = clip_prompts(key) or tuple(
            template.format(target=key) for template in PROMPTS
        )
        features = self.embed_prompts(prompts)
        self._text_cache[key] = features
        return features

    def embed_prompt(self, prompt: str) -> np.ndarray:
        """One prompt -> normalised text embedding (cached by prompt)."""
        key = prompt.strip().lower()
        cached = self._text_cache.get(key)
        if cached is not None:
            return cached
        self.load()
        assert self._text is not None
        with self._lock:
            output = self._run("text", {"input_ids": self._text_ids(prompt)})[0]
        features = self._normalise(output)
        self._text_cache[key] = features
        return features

    def embed_prompts(self, prompts: tuple[str, ...]) -> np.ndarray:
        """Average several prompt embeddings into one query vector."""
        vectors = [self.embed_prompt(prompt) for prompt in prompts]
        features = np.mean(np.stack(vectors), axis=0)
        return self._normalise(features)

    def embed_concepts(
        self, prompts: dict[str, tuple[str, ...]]
    ) -> dict[str, np.ndarray]:
        """Precompute one query vector per concept (sign type, place, ...)."""
        return {
            key: self.embed_prompts(tuple(value))
            for key, value in prompts.items()
            if value
        }

    @staticmethod
    def _normalise(features: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(features))
        return features / norm if norm else features

    def encode_image(self, image: np.ndarray | bytes) -> np.ndarray:
        self.load()
        assert self._image is not None
        tensor = _preprocess(image, self.image_size)
        with self._lock:
            features = np.asarray(
                self._run("image", {"pixel_values": tensor})
            )[0]
        norm = np.linalg.norm(features)
        return features / norm if norm else features

    def score(self, image: np.ndarray | bytes, text_embedding: np.ndarray) -> float:
        return float(np.dot(self.encode_image(image), text_embedding))

    def classify(
        self, image: np.ndarray | bytes, embeddings: dict[str, np.ndarray]
    ) -> list[tuple[str, float]]:
        """Encode the image once, score every concept, best first."""
        if not embeddings:
            return []
        features = self.encode_image(image)
        scores = [
            (key, float(np.dot(features, embedding)))
            for key, embedding in embeddings.items()
        ]
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores

    def best_strip(
        self, image: np.ndarray, text_embedding: np.ndarray
    ) -> tuple[str, float]:
        """Score left/center/right thirds and return the best (position, score)."""
        _, width = image.shape[:2]
        third = max(1, width // 3)
        strips = {
            "left": image[:, : third + third // 4],
            "ahead": image[:, third - third // 4 : 2 * third + third // 4],
            "right": image[:, 2 * third - third // 4 :],
        }
        best_position, best_score = "ahead", -1.0
        for position, crop in strips.items():
            value = self.score(crop, text_embedding)
            if value > best_score:
                best_position, best_score = position, value
        return best_position, best_score

    def best_tile(
        self,
        image: np.ndarray,
        text_embedding: np.ndarray,
        grid: tuple[int, int] | None = None,
        overlap: float = 0.2,
    ) -> tuple[str, float]:
        """Score overlapping zoomed tiles for small/far open-vocabulary objects.

        The whole-frame pass downsizes a 640x360 view and center-crops it, so a
        small cup or keys at the table edge can vanish. Tiles are closer to
        square and each is resized to 256 before CLIP's center crop, making the
        object several times larger. Returns (left/ahead/right, best score).
        """
        height, width = image.shape[:2]
        if width >= height:
            default_grid = (3, 2) if width / max(1, height) >= 1.15 else (2, 2)
        else:
            default_grid = (2, 3) if height / max(1, width) >= 1.15 else (2, 2)
        columns, rows = grid or default_grid
        columns, rows = max(1, int(columns)), max(1, int(rows))
        overlap = max(0.0, min(0.45, float(overlap)))

        def spans(length: int, count: int) -> list[tuple[int, int]]:
            if count <= 1 or length <= 1:
                return [(0, max(0, length))]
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

        best_position, best_score = "ahead", -1.0
        for y0, y1 in spans(height, rows):
            for x0, x1 in spans(width, columns):
                crop = image[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                value = self.score(crop, text_embedding)
                if value > best_score:
                    center_x = (x0 + x1) / 2.0
                    if center_x < width / 3.0:
                        position = "left"
                    elif center_x > 2.0 * width / 3.0:
                        position = "right"
                    else:
                        position = "ahead"
                    best_position, best_score = position, value
        return best_position, best_score
