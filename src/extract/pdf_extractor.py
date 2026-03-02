from __future__ import annotations
from pathlib import Path
from typing import List
import fitz  # PyMuPDF

from src.extract.ocr_extractor import ocr_bytes
from src.extract.table_extractor import extract_tables_pdfplumber


def _extract_text_from_page(page: fitz.Page) -> str:
    return (page.get_text("text") or "").strip()


def _ocr_full_page(page: fitz.Page, dpi: int = 220) -> str:
    zoom = dpi / 72
    try:
        pix = page.get_pixmap(
            matrix=fitz.Matrix(zoom, zoom),
            colorspace=fitz.csRGB,
            alpha=False,
        )
        return ocr_bytes(pix.tobytes("png"))
    except Exception:
        return ""


def extract_pdf_smart(
    pdf_path: Path,
    min_text_chars: int = 80,
    dpi_ocr: int = 220,
    include_tables: bool = True,
) -> str:
    """
    - Texte normal page par page
    - Si page quasi vide -> OCR page entière
    - + Extraction des tableaux via pdfplumber (ajout en fin)
    """
    doc = fitz.open(str(pdf_path))
    final_parts: List[str] = []

    for i, page in enumerate(doc, start=1):
        page_text = _extract_text_from_page(page)

        if len(page_text) < min_text_chars:
            ocr_text = _ocr_full_page(page, dpi=dpi_ocr)
            final_parts.append(f"--- PAGE {i} (OCR PAGE ENTIÈRE) ---\n{ocr_text}".strip())
        else:
            final_parts.append(f"--- PAGE {i} ---\n{page_text}".strip())

    doc.close()

    if include_tables:
        try:
            tables = extract_tables_pdfplumber(pdf_path)
            if tables:
                final_parts.append("--- TABLEAUX (PDFPLUMBER) ---")
                for t in tables:
                    final_parts.append(f"[TABLE p.{t.page}]\n{t.text_flat}".strip())
        except Exception as e:
            final_parts.append(f"--- TABLEAUX (ERREUR) ---\n{e}")

    return "\n\n".join(final_parts).strip()