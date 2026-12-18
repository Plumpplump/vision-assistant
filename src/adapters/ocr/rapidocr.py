# Author: David Li, SISHK

"""Thin wrapper around RapidOCR's PP-OCR ONNX bundle.

RapidOCR packages the PP-OCR detection + recognition ONNX models and their
pre/post-processing. It is optional: if the package is absent, the reader
reports why and returns no lines. Install it in the dev environment with::

    pip install rapidocr onnxruntime

The runtime remains offline; the package ships its models in the wheel.
PP-OCRv5 mobile det+rec can be dropped into the same wrapper if you export
them yourself, but the size/quality trade-off should be measured on real HK
floor panels first.
"""

from __future__ import annotations

from typing import Any

import importlib.util

import cv2
import numpy as np

from domain.ocr import TextLine

# Import RapidOCR lazily. The package pulls shapely/Pillow/pyclipper and an
# ONNX pipeline; importing it at module load made app startup and the unit
# suite pay for OCR even when no floor sign was read.
RapidOCR = None  # type: ignore[assignment]


class RapidOcrReader:
    name = "rapidocr"

    def __init__(self) -> None:
        self._engine: Any = None
        self._error: str | None = None

    @property
    def error(self) -> str | None:
        if self._error:
            return self._error
        if (
            importlib.util.find_spec("rapidocr") is None
            and importlib.util.find_spec("rapidocr_onnxruntime") is None
        ):
            return (
                "RapidOCR/PP-OCR is not installed. "
                "pip install rapidocr onnxruntime"
            )
        return None

    def available(self) -> bool:
        return self.error is None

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
        try:
            result = self._engine(image)
        except Exception:
            return []
        # RapidOCR 3.x returns an object with .txts/.scores; 1.x returned a
        # (result, elapse) tuple of [box, text, score] rows.
        if hasattr(result, "txts") and hasattr(result, "scores"):
            lines: list[TextLine] = []
            for text, score in zip(result.txts, result.scores):
                if str(text).strip():
                    lines.append(
                        TextLine(text=str(text).strip(), confidence=float(score))
                    )
            return lines
        if isinstance(result, tuple):
            result = result[0]
        return self._normalise(result)

    @staticmethod
    def _normalise(result: Any) -> list[TextLine]:
        lines: list[TextLine] = []
        if not result:
            return lines
        for item in result:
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


def create_text_reader(name: str = "auto") -> RapidOcrReader | UnavailableTextReader:
    requested = (name or "auto").strip().lower()
    if requested in {"auto", "rapidocr", "ppocr", "pp-ocr"}:
        reader = RapidOcrReader()
        if reader.available():
            return reader
        return UnavailableTextReader(reader.error or "OCR is unavailable.")
    if requested in {"none", "off", ""}:
        return UnavailableTextReader("OCR is disabled.")
    return UnavailableTextReader(f"Unknown text reader: {name}")
