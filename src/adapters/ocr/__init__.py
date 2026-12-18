# Author: David Li, SISHK

"""Text readers used for floor signs (optional)."""

from .rapidocr import RapidOcrReader, UnavailableTextReader, create_text_reader

__all__ = ["RapidOcrReader", "UnavailableTextReader", "create_text_reader"]
