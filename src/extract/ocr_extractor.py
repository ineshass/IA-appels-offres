from __future__ import annotations
from typing import List, Optional
import easyocr

_READER: Optional[easyocr.Reader] = None


def get_reader(langs: List[str] = ["fr", "en"], gpu: bool = False) -> easyocr.Reader:
    global _READER
    if _READER is None:
        _READER = easyocr.Reader(langs, gpu=gpu)
    return _READER


def ocr_bytes(image_bytes: bytes) -> str:
    reader = get_reader()
    lines = reader.readtext(image_bytes, detail=0)
    return "\n".join(lines).strip()