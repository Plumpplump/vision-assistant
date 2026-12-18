# Author: David Li, SISHK

"""Standalone sherpa-onnx ASR worker.

sherpa-onnx bundles ONNX Runtime 1.28.2. The main process uses the Python
``onnxruntime`` package for YOLO, TTS, CLIP and the VLM; keeping sherpa in its
own process prevents the two native runtimes from corrupting each other.

Run as a module (never import this module's ``main`` in the app)::

    python -m adapters.speech.sherpa_worker <model-root> <threads> <backend>

Frames are 4-byte big-endian length + pickle, in both directions:

    child -> parent: ("ready", None) | ("error", message)
    parent -> child: ("asr", float32 ndarray) | ("stop", None)
    child -> parent: ("ok", text) | ("error", message)
"""

from __future__ import annotations

import sys

import numpy as np

from adapters.ipc import read_frame, write_frame

SAMPLE_RATE = 16000


def _load_recognizer(root, num_threads: int, backend: str):
    import sherpa_onnx

    if backend == "zipformer":
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(root / "tokens.txt"),
            encoder=str(root / "encoder.int8.onnx"),
            decoder=str(root / "decoder.int8.onnx"),
            joiner=str(root / "joiner.int8.onnx"),
            num_threads=num_threads,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            decoding_method="greedy_search",
        )
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(root / "encoder.int8.onnx"),
        decoder=str(root / "decoder.int8.onnx"),
        joiner=str(root / "joiner.int8.onnx"),
        tokens=str(root / "tokens.txt"),
        model_type="nemo_transducer",
        num_threads=num_threads,
        sample_rate=SAMPLE_RATE,
    )


def _transcribe(recognizer, backend: str, samples: np.ndarray) -> str:
    audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
    if backend == "zipformer":
        stream = recognizer.create_stream()
        for start in range(0, len(audio), 1600):
            stream.accept_waveform(SAMPLE_RATE, audio[start : start + 1600])
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
        return str(recognizer.get_result(stream)).strip()
    stream = recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, audio)
    recognizer.decode_stream(stream)
    return str(stream.result.text).strip()


def main() -> None:
    """Entry point for ``python -m adapters.speech.sherpa_worker``."""
    from pathlib import Path

    # Protocol output; redirect any library print() to stderr.
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    root = Path(sys.argv[1])
    num_threads = int(sys.argv[2])
    backend = sys.argv[3]
    try:
        recognizer = _load_recognizer(root, num_threads, backend)
    except Exception as exc:  # pragma: no cover - native/model failure
        write_frame(output, ("error", str(exc)))
        return
    write_frame(output, ("ready", None))
    while True:
        try:
            command, payload = read_frame(sys.stdin.buffer)
        except EOFError:
            break
        if command == "stop":
            break
        if command != "asr":
            continue
        try:
            write_frame(output, ("ok", _transcribe(recognizer, backend, payload)))
        except Exception as exc:  # pragma: no cover - decode failure
            write_frame(output, ("error", str(exc)))


if __name__ == "__main__":
    main()
