# Author: David Li, SISHK

"""PP-OCRv6-small reader bundled with the app.

The ONNX models live in ``src/assets/models/ppocr-v6-small/`` and are loaded
through the optional ``rapidocr`` package (pre/post-processing only). Runtime
stays fully offline: if either the package or the bundled weights are missing
the reader reports why and returns no lines.

Bundled files (PP-OCRv6 small, Apache-2.0, RapidAI/RapidOCR v3.10.0):

* ``PP-OCRv6_det_small.onnx`` — text detection (9.9 MB)
* ``PP-OCRv6_rec_small.onnx`` — text recognition (21.2 MB)
* ``ch_ppocr_mobile_v2.0_cls_mobile.onnx`` — optional 180° line classifier
  (0.6 MB)
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from adapters.paths import model_path
from domain.ocr import TextLine

MODEL_NAME = "ppocr-v6-small"
DET_FILE = "PP-OCRv6_det_small.onnx"
REC_FILE = "PP-OCRv6_rec_small.onnx"
CLS_FILE = "ch_ppocr_mobile_v2.0_cls_mobile.onnx"
MIN_CONFIDENCE = 0.45

# Import RapidOCR lazily. The package pulls shapely/Pillow/pyclipper and an
# ONNX pipeline; importing it at module load made app startup and the unit
# suite pay for OCR even when no text is read.
RapidOCR = None  # type: ignore[assignment]


class RapidOcrReader:
    name = "ppocr-v6-small"

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory) if directory else model_path(MODEL_NAME)
        self._engine: Any = None
        self._error: str | None = None

    def _missing_files(self) -> list[str]:
        return [
            name
            for name in (DET_FILE, REC_FILE)
            if not (self.directory / name).is_file()
        ]

    @property
    def error(self) -> str | None:
        if self._error:
            return self._error
        if (
            importlib.util.find_spec("rapidocr") is None
            and importlib.util.find_spec("rapidocr_onnxruntime") is None
        ):
            return (
                "RapidOCR/PP-OCR post-processing is not installed. "
                "pip install rapidocr onnxruntime"
            )
        missing = self._missing_files()
        if missing:
            return (
                f"PP-OCRv6-small bundle incomplete under {self.directory}: "
                + ", ".join(missing)
            )
        return None

    def available(self) -> bool:
        return self.error is None

    def _params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "Det.model_path": str(self.directory / DET_FILE),
            "Rec.model_path": str(self.directory / REC_FILE),
            "Global.log_level": "error",
            "Global.text_score": MIN_CONFIDENCE,
        }
        cls_file = self.directory / CLS_FILE
        if cls_file.is_file():
            params["Cls.model_path"] = str(cls_file)
        else:
            params["Global.use_cls"] = "false"
        return params

    def _load(self) -> None:
        if self._engine is not None:
            return
        if self.error:
            raise RuntimeError(self.error)
        global RapidOCR
        if RapidOCR is None:
            try:  # RapidOCR 3.x supports Python 3.13/3.14
                from rapidocr import RapidOCR as engine_class
            except Exception:
                try:  # older package, Python < 3.13
                    from rapidocr_onnxruntime import RapidOCR as engine_class
                except Exception as exc:  # pragma: no cover
                    self._error = (
                        "RapidOCR/PP-OCR failed to import: " + str(exc)
                    )
                    raise RuntimeError(self._error) from exc
            RapidOCR = engine_class  # type: ignore[assignment]
        try:
            self._engine = RapidOCR(params=self._params())
        except TypeError:  # pragma: no cover - older rapidocr_onnxruntime
            self._engine = RapidOCR()

    def read(self, image: np.ndarray | bytes) -> list[TextLine]:
        try:
            self._load()
        except Exception:
            return []
        if isinstance(image, bytes):
            decoded = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                return []
            image = decoded
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return []
        try:
            result = self._engine(image)
        except Exception:
            return []
        return self._normalise_result(result)

    @classmethod
    def _normalise_result(cls, result: Any) -> list[TextLine]:
        if result is None:
            return []
        # RapidOCR 3.x returns an object with .txts/.scores; sometimes both
        # are None when detection found no text.
        if hasattr(result, "txts"):
            txts = getattr(result, "txts", None)
            scores = getattr(result, "scores", None)
            if txts is None:
                return []
            try:
                count = len(txts)
            except TypeError:
                return []
            lines: list[TextLine] = []
            for index in range(count):
                text = str(txts[index]).strip()
                if not text:
                    continue
                try:
                    score = float(scores[index]) if scores is not None else 0.0
                except (IndexError, TypeError, ValueError):
                    score = 0.0
                lines.append(TextLine(text=text, confidence=score))
            return lines
        if isinstance(result, tuple):
            result = result[0]
        return cls._normalise(result)

    @staticmethod
    def _normalise(result: Any) -> list[TextLine]:
        lines: list[TextLine] = []
        if result is None:
            return lines
        try:
            items = list(result)
        except TypeError:
            return lines
        for item in items:
            # RapidOCR returns [box, text, score]; some versions wrap it in a
            # dict or return only (text, score).
            text = ""
            score = 0.0
            if isinstance(item, dict):
                text = str(item.get("text", ""))
                score = float(item.get("score", 0.0) or 0.0)
            elif isinstance(item, (list, tuple)):
                if len(item) >= 3:
                    text = str(item[1])
                    score = float(item[2] or 0.0)
                elif len(item) == 2:
                    text = str(item[0])
                    score = float(item[1] or 0.0)
            if text.strip():
                lines.append(TextLine(text=text.strip(), confidence=score))
        return lines


class UnavailableTextReader:
    name = "unavailable"

    def __init__(self, error: str) -> None:
        self.error = error

    def available(self) -> bool:
        return False

    def read(self, image: np.ndarray | bytes) -> list[TextLine]:
        return []


def create_text_reader(
    name: str = "auto", directory: str | Path | None = None
) -> RapidOcrReader | UnavailableTextReader:
    requested = (name or "auto").strip().lower()
    if requested in {
        "auto",
        "rapidocr",
        "ppocr",
        "pp-ocr",
        "ppocr-v6",
        "pp-ocrv6",
        "ppocr-v6-small",
    }:
        reader = RapidOcrReader(directory)
        if reader.available():
            return reader
        return UnavailableTextReader(reader.error or "OCR is unavailable.")
    if requested in {"none", "off", ""}:
        return UnavailableTextReader("OCR is disabled.")
    return UnavailableTextReader(f"Unknown text reader: {name}")
