# src/extract/classic_extract_service.py

import importlib
from typing import List


def _call_first_existing(module_path: str, candidates: List[str], file_path: str) -> str:
    mod = importlib.import_module(module_path)

    for fn_name in candidates:
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            return fn(file_path)

    raise RuntimeError(
        f"Aucune fonction trouvée dans {module_path}. Fonctions testées: {candidates}"
    )


def classic_extract_text(file_path: str) -> str:
    """
    Extraction locale du texte selon le type de fichier.
    Utilisée par :
    - fallback hybride
    - fallback local total
    """

    ext = file_path.lower().split(".")[-1]

    try:
        if ext == "pdf":
            return _call_first_existing(
                "src.extract.pdf_extractor",
                ["extract_pdf_smart", "extract_text_from_pdf"],
                file_path
            )

        if ext == "docx":
            return _call_first_existing(
                "src.extract.docx_extractor",
                ["extract_docx_smart", "extract_text_from_docx"],
                file_path
            )

        if ext in ["png", "jpg", "jpeg", "webp"]:
            mod = importlib.import_module("src.extract.ocr_extractor")
            ocr_bytes = getattr(mod, "ocr_bytes")

            with open(file_path, "rb") as f:
                return ocr_bytes(f.read())

    except Exception as e:
        raise RuntimeError(f"Classic extraction failed: {e}")

    raise RuntimeError(f"Unsupported file type: {ext}")