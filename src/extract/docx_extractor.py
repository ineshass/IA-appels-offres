from __future__ import annotations
from pathlib import Path
from typing import List, Tuple
from docx import Document
import zipfile
from PIL import Image
import io

from src.extract.ocr_extractor import ocr_bytes


def _extract_docx_text(docx_path: Path) -> str:
    doc = Document(str(docx_path))
    lines = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    return "\n".join(lines).strip()


def _iter_docx_images(docx_path: Path) -> List[Tuple[str, bytes]]:
    images: List[Tuple[str, bytes]] = []
    with zipfile.ZipFile(docx_path, "r") as z:
        for name in z.namelist():
            if name.startswith("word/media/"):
                images.append((name, z.read(name)))
    return images


def _is_big_image(img_bytes: bytes, min_width: int = 500, min_height: int = 500) -> bool:
    try:
        im = Image.open(io.BytesIO(img_bytes))
        w, h = im.size
        return (w >= min_width) or (h >= min_height)
    except Exception:
        return True


def extract_docx_smart(docx_path: Path, ocr_only_big_images: bool = True) -> str:
    parts: List[str] = []

    text = _extract_docx_text(docx_path)
    if text:
        parts.append("--- DOCX TEXTE ---\n" + text)

    images = _iter_docx_images(docx_path)
    ocr_parts: List[str] = []

    for name, img_bytes in images:
        if ocr_only_big_images and not _is_big_image(img_bytes):
            continue

        t = ocr_bytes(img_bytes)
        if t.strip():
            ocr_parts.append(f"[{name}]\n{t}")

    if ocr_parts:
        parts.append("--- DOCX OCR IMAGES ---\n" + "\n\n".join(ocr_parts))

    return "\n\n".join(parts).strip()