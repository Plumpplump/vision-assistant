# Author: David Li, SISHK

"""SmolVLM2-500M vision-language runner (ONNX q4, greedy decode).

The bundle is the official Hugging Face ONNX export split into three graphs:

* ``vision_encoder_q4.onnx`` — SigLIP-style encoder; one 512x512 image becomes
  64 image tokens of width 960;
* ``embed_tokens_q4.onnx`` — Llama-style token embeddings (vocab 49280);
* ``decoder_model_merged_q4.onnx`` — merged prefill/decode graph with KV cache.

We replace the 64 ``<image>`` placeholder positions in ``inputs_embeds`` with
the vision features, prefill once, then greedily decode a short spoken answer
with the KV cache. No torch, no transformers and no downloads at runtime.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from adapters.paths import models_dir

MODEL_NAME = "smolvlm2-500m"
DEFAULT_VARIANT = "q4"
DEFAULT_IMAGE_SIZE = 512
MAX_NEW_TOKENS = 44
IMAGE_TOKEN = "<image>"
GLOBAL_IMAGE_TOKEN = "<global-img>"
FAKE_IMAGE_TOKEN = "<fake_token_around_image>"
END_OF_UTTERANCE = "<end_of_utterance>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
DEFAULT_QUESTION = "What is this? Describe it briefly."
SYSTEM_NOTE = (
    "You are a concise assistant for a blind person. Answer about the image in "
    "one short sentence, at most 15 words. Only describe what is clearly "
    "visible; never guess."
)

_ONNX_DTYPES: dict[str, type[np.generic]] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(bfloat16)": np.float32,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
}


def _log(message: str) -> None:
    try:
        print(message, flush=True)
    except (BrokenPipeError, OSError):
        pass


def _variant() -> str:
    return os.getenv("VISIONASSIST_SMOLVLM_VARIANT", DEFAULT_VARIANT)


def model_files(variant: str) -> tuple[str, ...]:
    return (
        "tokenizer.json",
        "config.json",
        f"vision_encoder_{variant}.onnx",
        f"embed_tokens_{variant}.onnx",
        f"decoder_model_merged_{variant}.onnx",
    )


def find_model_dir(
    model_dir: str | Path | None = None, variant: str | None = None
) -> Path | None:
    variant = variant or _variant()
    if model_dir is not None:
        candidate = Path(model_dir)
        return candidate if _complete(candidate, variant) else None
    override = os.getenv("VISIONASSIST_SMOLVLM_DIR")
    candidates = [Path(override)] if override else []
    candidates += [models_dir() / MODEL_NAME, models_dir() / f"{MODEL_NAME}-{variant}"]
    for candidate in candidates:
        if _complete(candidate, variant):
            return candidate
    return None


def _complete(path: Path, variant: str) -> bool:
    return all((path / name).is_file() for name in model_files(variant))


def bundle_available() -> bool:
    return find_model_dir() is not None


def clean_description(
    text: str, max_words: int = 20, max_sentences: int = 1
) -> str:
    """Short answer, no role prefixes, bounded to one or two sentences."""
    text = " ".join(text.replace("\n", " ").split())
    for prefix in (
        "The image shows ",
        "This is an image of ",
        "In the image, ",
        "The image is of ",
    ):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix) :]
    if max_sentences <= 1:
        for index, char in enumerate(text):
            if char in ".!?" and index > 8:
                text = text[: index + 1]
                break
    else:
        parts = [
            part.strip()
            for part in __import__("re").split(r"(?<=[.!?])\s+", text)
            if part.strip()
        ]
        text = " ".join(parts[:max_sentences])
    words = text.split()
    if len(words) > max_words:
        text = " ".join(words[:max_words]).rstrip(",;:") + "."
    if text and text[-1] not in ".!?":
        text += "."
    return text[:1].upper() + text[1:]


def _decode_frame(frame: bytes | np.ndarray) -> np.ndarray:
    if isinstance(frame, bytes):
        image = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("could not decode image bytes")
        return image
    image = np.asarray(frame)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"unsupported frame shape: {image.shape}")
    return image


def prepare_image(
    frame: bytes | np.ndarray,
    size: int = DEFAULT_IMAGE_SIZE,
    detail: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One BGR image as ``(pixel_values, pixel_attention_mask)``.

    The longest edge is resized to ``size`` (512), keeping aspect ratio, then
    padded to a square with zeros. Pixel values are rescaled to 0..1 and
    normalised with mean 0.5, std 0.5, matching SmolVLM's SigLIP processor.
    ``detail`` optionally caps the effective source resolution before the
    fixed 512 px encoder sees it (the Settings "Description detail" slider).
    """
    image = _decode_frame(frame)
    height, width = image.shape[:2]
    if detail is not None and detail > 0 and max(height, width) > detail:
        scale = detail / float(max(height, width))
        image = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        height, width = image.shape[:2]
    if width >= height:
        new_width = size
        new_height = int(new_width * height / width)
        if new_height % 2:
            new_height = min(size, new_height + 1)
    else:
        new_height = size
        new_width = int(new_height * width / height)
        if new_width % 2:
            new_width = min(size, new_width + 1)
    new_width = max(1, min(size, new_width))
    new_height = max(1, min(size, new_height))
    resized = cv2.resize(
        image, (new_width, new_height), interpolation=cv2.INTER_LINEAR
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - 0.5) / 0.5
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    canvas[:new_height, :new_width] = rgb
    pixels = canvas.transpose(2, 0, 1)[None, None].astype(np.float32)
    mask = np.zeros((size, size), dtype=bool)
    mask[:new_height, :new_width] = True
    return np.ascontiguousarray(pixels), mask[None, None]


def image_seq_len(processor_config: dict) -> int:
    value = processor_config.get("image_seq_len")
    if isinstance(value, int) and value > 0:
        return value
    # (512 / 16)^2 patches, pixel-shuffled by scale 4 -> 64 tokens.
    return int(((DEFAULT_IMAGE_SIZE // 16) ** 2) / (4**2))


def build_prompt(
    tokenizer: Tokenizer,
    question: str = DEFAULT_QUESTION,
    image_tokens: int = 64,
    system_note: str | None = SYSTEM_NOTE,
) -> str:
    """Render SmolVLM2's chat template for one image + one question."""
    image_block = (
        FAKE_IMAGE_TOKEN
        + GLOBAL_IMAGE_TOKEN
        + IMAGE_TOKEN * int(image_tokens)
        + FAKE_IMAGE_TOKEN
    )
    system = ""
    if system_note:
        system = f"{IM_START}System:{system_note}{END_OF_UTTERANCE}\n"
    return (
        f"{system}{IM_START}User:{image_block}"
        f"{(question or DEFAULT_QUESTION).strip()}"
        f"{END_OF_UTTERANCE}\nAssistant:"
    )


def _input_dtype(arg: ort.NodeArg) -> type[np.generic]:
    return _ONNX_DTYPES.get(arg.type, np.float32)


def _zero_caches(session: ort.InferenceSession) -> dict[str, np.ndarray]:
    feeds: dict[str, np.ndarray] = {}
    for arg in session.get_inputs():
        name = arg.name
        if not name.startswith("past_key_values"):
            continue
        dims: list[int] = []
        for dim in arg.shape:
            if isinstance(dim, int):
                dims.append(dim)
            elif dim == "batch_size":
                dims.append(1)
            elif dim == "past_sequence_length":
                dims.append(0)
            else:
                dims.append(1)
        feeds[name] = np.zeros(dims, dtype=_input_dtype(arg))
    return feeds


def _cache_feed_names(output_names: Sequence[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for name in output_names:
        if name.startswith("present"):
            mapping[name] = name.replace("present", "past_key_values", 1)
    return mapping


@dataclass(frozen=True)
class Description:
    text: str
    latency_ms: float
    tokens: int
    image_size: tuple[int, int]
    image_tokens: int


class SmolVlmRunner:
    """Loads the ONNX bundle once and answers one crop at a time."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        variant: str | None = None,
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> None:
        self.variant = variant or _variant()
        self.model_dir = find_model_dir(model_dir, self.variant)
        self.max_new_tokens = max_new_tokens
        self._tokenizer: Tokenizer | None = None
        self._vision: ort.InferenceSession | None = None
        self._embed: ort.InferenceSession | None = None
        self._decoder: ort.InferenceSession | None = None
        self._image_token_id = -1
        self._image_seq_len = 64
        self._eos: set[int] = set()
        self._cache_feeds: dict[str, str] = {}
        self._ready = False
        self._load_error: Exception | None = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._system_note: str | None = SYSTEM_NOTE

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def error(self) -> str | None:
        if self._ready:
            return None
        if self.model_dir is None:
            return (
                "SmolVLM2 bundle is missing under src/assets/models/smolvlm2-500m "
                "(fetch with `python tools/fetch_models.py --vision`)."
            )
        if self._load_error is not None:
            return str(self._load_error)
        return None

    def _options(self) -> ort.SessionOptions:
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        options.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
        return options

    def load(self) -> None:
        with self._load_lock:
            if self._ready:
                return
            if self._load_error is not None:
                raise self._load_error
            if self.model_dir is None:
                self._load_error = RuntimeError(
                    "SmolVLM2 bundle not found under src/assets/models/smolvlm2-500m "
                    "(or set VISIONASSIST_SMOLVLM_DIR)."
                )
                raise self._load_error
            try:
                started = time.perf_counter()
                self._tokenizer = Tokenizer.from_file(
                    str(self.model_dir / "tokenizer.json")
                )
                config = json.loads((self.model_dir / "config.json").read_text())
                self._image_token_id = int(
                    config.get("image_token_id", 49190)
                    or self._tokenizer.token_to_id(IMAGE_TOKEN)
                    or -1
                )
                processor_path = self.model_dir / "processor_config.json"
                processor = (
                    json.loads(processor_path.read_text())
                    if processor_path.is_file()
                    else {}
                )
                self._image_seq_len = image_seq_len(processor)
                generation_file = self.model_dir / "generation_config.json"
                generation = (
                    json.loads(generation_file.read_text())
                    if generation_file.is_file()
                    else {}
                )
                eos_ids = generation.get("eos_token_id", [])
                if isinstance(eos_ids, int):
                    eos_ids = [eos_ids]
                self._eos = {int(token) for token in eos_ids}
                for text in (END_OF_UTTERANCE, IM_END, "<|endoftext|>"):
                    token = self._tokenizer.token_to_id(text)
                    if token is not None:
                        self._eos.add(int(token))
                options = self._options()
                self._vision = ort.InferenceSession(
                    str(self.model_dir / f"vision_encoder_{self.variant}.onnx"),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                self._embed = ort.InferenceSession(
                    str(self.model_dir / f"embed_tokens_{self.variant}.onnx"),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                self._decoder = ort.InferenceSession(
                    str(self.model_dir / f"decoder_model_merged_{self.variant}.onnx"),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                output_names = [output.name for output in self._decoder.get_outputs()]
                self._cache_feeds = _cache_feed_names(output_names)
                self._ready = True
                _log(
                    "[vision-assist] SmolVLM2-500M sessions loaded in "
                    f"{time.perf_counter() - started:.1f}s"
                )
            except Exception as exc:
                self._load_error = exc
                _log(f"[vision-assist] SmolVLM2 load failed: {exc}")
                raise

    def _prompt_ids(self, question: str) -> tuple[np.ndarray, int]:
        assert self._tokenizer is not None
        prompt = build_prompt(
            self._tokenizer,
            question,
            image_tokens=self._image_seq_len,
            system_note=self._system_note,
        )
        ids = self._tokenizer.encode(prompt, add_special_tokens=False).ids
        image_tokens = sum(1 for token in ids if token == self._image_token_id)
        if image_tokens != self._image_seq_len:
            raise RuntimeError(
                f"prompt has {image_tokens} image tokens, "
                f"expected {self._image_seq_len}"
            )
        return np.array([ids], dtype=np.int64), image_tokens

    def describe(
        self,
        frame: bytes | np.ndarray,
        question: str = DEFAULT_QUESTION,
        detail: int | None = None,
    ) -> Description:
        self.load()
        assert self._tokenizer is not None
        assert self._vision is not None
        assert self._embed is not None
        assert self._decoder is not None
        started = time.perf_counter()
        with self._run_lock:
            effective = None
            if detail is not None:
                effective = max(96, min(DEFAULT_IMAGE_SIZE, int(detail)))
            pixel_values, pixel_mask = prepare_image(
                frame, DEFAULT_IMAGE_SIZE, detail=effective
            )
            features = self._vision.run(
                None,
                {
                    "pixel_values": pixel_values,
                    "pixel_attention_mask": pixel_mask,
                },
            )[0]
            features = np.asarray(features, dtype=np.float32)
            if features.ndim == 3:
                features = features[0]
            if features.shape[0] != self._image_seq_len:
                raise RuntimeError(
                    f"vision encoder returned {features.shape[0]} tokens, "
                    f"expected {self._image_seq_len}"
                )

            input_ids, image_tokens = self._prompt_ids(question)
            inputs_embeds = self._embed.run(None, {"input_ids": input_ids})[0]
            inputs_embeds = np.asarray(inputs_embeds, dtype=np.float32)
            positions = input_ids[0] == self._image_token_id
            if int(positions.sum()) != features.shape[0]:
                raise RuntimeError("image token positions do not match features")
            inputs_embeds[0, positions] = features

            length = int(input_ids.shape[1])
            feeds: dict[str, np.ndarray] = {
                "inputs_embeds": inputs_embeds,
                "attention_mask": np.ones((1, length), dtype=np.int64),
                "position_ids": np.arange(length, dtype=np.int64)[None, :],
                **_zero_caches(self._decoder),
            }
            outputs = self._decoder.run(None, feeds)
            names = [output.name for output in self._decoder.get_outputs()]
            logits = np.asarray(outputs[0], dtype=np.float32)
            cache = {
                self._cache_feeds.get(name, name): value
                for name, value in zip(names[1:], outputs[1:])
            }
            next_token = int(np.argmax(logits[0, -1]))
            generated: list[int] = []
            current = length
            for _ in range(self.max_new_tokens):
                if next_token in self._eos:
                    break
                generated.append(next_token)
                # Small VLMs can fall into a token loop on out-of-distribution
                # graphics (for example "E, E, E, ..."). Stop early and let
                # the caller treat the result as unreadable.
                if len(generated) >= 3 and generated[-1] == generated[-2] == generated[-3]:
                    break
                token_ids = np.array([[next_token]], dtype=np.int64)
                token_embed = self._embed.run(None, {"input_ids": token_ids})[0]
                feeds = {
                    "inputs_embeds": np.asarray(token_embed, dtype=np.float32),
                    "attention_mask": np.ones((1, current + 1), dtype=np.int64),
                    "position_ids": np.array([[current]], dtype=np.int64),
                    **cache,
                }
                outputs = self._decoder.run(None, feeds)
                logits = np.asarray(outputs[0], dtype=np.float32)
                cache = {
                    self._cache_feeds.get(name, name): value
                    for name, value in zip(names[1:], outputs[1:])
                }
                current += 1
                next_token = int(np.argmax(logits[0, -1]))

        text = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
        words = [word.lower() for word in __import__("re").findall(r"[A-Za-z0-9]+", text)]
        if len(words) >= 3 and len(set(words)) <= max(1, len(words) // 3):
            # Repeated garbage from a tiny VLM is worse than abstaining.
            text = ""
        return Description(
            text=text,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            tokens=len(generated),
            image_size=(DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE),
            image_tokens=image_tokens,
        )
