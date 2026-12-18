# Author: David Li, SISHK

"""Speech recognition adapters.

Parakeet TDT 110M is the default: on the 73-clip LibriSpeech dummy benchmark it
scored 4.6 % WER at RTF 0.055, vs 9.2 % / 0.129 for the streaming zipformer
(``docs/asr-benchmark.md``). Both backends run in a **separate process** because
sherpa-onnx bundles its own ONNX Runtime; loading it next to the Python
``onnxruntime`` package used by YOLO/TTS/CLIP/Qwen corrupts those models and can
crash the process. The worker protocol lives in ``sherpa_worker.py``.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Protocol

import numpy as np

from adapters.ipc import read_with_timeout, write_frame
from adapters.paths import model_path

WORKER_START_TIMEOUT = 30.0
WORKER_ASR_TIMEOUT = 60.0


class AsrError(Exception):
    """Raised when recognition is unavailable or fails."""


class Asr(Protocol):
    name: str

    @property
    def error(self) -> str | None: ...

    def load(self) -> None: ...

    def transcribe(self, samples: np.ndarray) -> str: ...


class UnavailableAsr:
    name = "unavailable"

    def __init__(self, reason: str) -> None:
        self._reason = reason

    @property
    def error(self) -> str | None:
        return self._reason

    def load(self) -> None:
        raise AsrError(self._reason)

    def transcribe(self, samples: np.ndarray) -> str:
        raise AsrError(self._reason)


class _SubprocessAsr:
    """Base for a sherpa-onnx backend running in a separate Python process."""

    backend = ""
    model_name = ""
    files = (
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "joiner.int8.onnx",
        "tokens.txt",
    )

    def __init__(self, directory=None, num_threads: int = 2) -> None:
        self._root = Path(directory) if directory else model_path(self.model_name)
        self._threads = num_threads
        self._proc: subprocess.Popen | None = None
        self._stdin = None
        self._stdout = None
        self._lock = threading.Lock()
        self._error: str | None = None

    @property
    def error(self) -> str | None:
        if self._error:
            return self._error
        if importlib.util.find_spec("sherpa_onnx") is None:
            return "sherpa-onnx is not installed; the ASR worker cannot start."
        missing = [
            str(self._root / name)
            for name in self.files
            if not (self._root / name).is_file()
        ]
        if missing:
            return f"{self.name} assets are missing: " + ", ".join(missing)
        return None

    def _environment(self) -> dict[str, str]:
        env = os.environ.copy()
        # asr.py lives in src/adapters/speech/; the worker module must import
        # from src/ even when the app was started from another directory.
        source_root = str(Path(__file__).resolve().parents[2])
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = os.pathsep.join(
            value for value in (source_root, existing) if value
        )
        return env

    def load(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            if self.error:
                raise AsrError(self.error)
            command = [
                sys.executable,
                str(Path(__file__).with_name("sherpa_worker.py")),
                str(self._root),
                str(self._threads),
                self.backend,
            ]
            try:
                proc = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=None,
                    env=self._environment(),
                    bufsize=0,
                )
            except OSError as exc:
                self._error = f"{self.name} worker could not start: {exc}"
                raise AsrError(self._error) from exc
            try:
                status, payload = read_with_timeout(
                    proc.stdout, WORKER_START_TIMEOUT
                )
            except Exception as exc:
                proc.terminate()
                try:
                    proc.wait(1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                self._error = f"{self.name} worker failed to start: {exc}"
                raise AsrError(self._error) from exc
            if status != "ready":
                proc.terminate()
                try:
                    proc.wait(1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                self._error = f"{self.name} worker failed: {payload}"
                raise AsrError(self._error)
            self._proc = proc
            self._stdin = proc.stdin
            self._stdout = proc.stdout
            self._error = None

    def transcribe(self, samples: np.ndarray) -> str:
        self.load()
        audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        with self._lock:
            if self._stdin is None or self._stdout is None:
                raise AsrError(self._error or f"{self.name} worker unavailable")
            try:
                write_frame(self._stdin, ("asr", audio))
                status, payload = read_with_timeout(
                    self._stdout, WORKER_ASR_TIMEOUT
                )
            except Exception as exc:
                self._error = f"{self.name} worker stopped: {exc}"
                raise AsrError(self._error) from exc
        if status != "ok":
            raise AsrError(str(payload))
        return str(payload).strip()

    def close(self) -> None:
        with self._lock:
            proc, stdin = self._proc, self._stdin
            self._proc = None
            self._stdin = None
            self._stdout = None
            if stdin is not None:
                try:
                    write_frame(stdin, ("stop", None))
                except (EOFError, OSError):
                    pass
                try:
                    stdin.close()
                except OSError:
                    pass
            if proc is not None:
                try:
                    proc.wait(2.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(1.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()


class ParakeetAsr(_SubprocessAsr):
    """Offline NeMo TDT transducer; one utterance per call, in a worker."""

    name = "parakeet-110m"
    backend = "parakeet"
    model_name = "asr-parakeet-110m"


class ZipformerAsr(_SubprocessAsr):
    """Streaming zipformer used utterance-at-a-time, in a worker."""

    name = "zipformer-en"
    backend = "zipformer"
    model_name = "asr-zipformer-en"


def create_asr(name: str | None = None) -> Asr:
    """Backend by name; a missing worker reports an error, never crashes."""
    requested = (name or os.getenv("VISIONASSIST_ASR") or "parakeet").strip().lower()
    if requested in {"parakeet", "parakeet-110m", "nemo"}:
        return ParakeetAsr()
    if requested in {"zipformer", "zipformer-en", "streaming"}:
        return ZipformerAsr()
    return UnavailableAsr(
        f"Unknown ASR backend {requested!r}. Use 'parakeet' or 'zipformer'."
    )
