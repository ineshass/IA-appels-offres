from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple
import re

import fitz  # PyMuPDF
from src.extract.table_extractor import extract_tables_pdfplumber


@dataclass
class PageQuality:
    page: int
    text_len: int
    empty_ratio: float
    has_tables: bool
    score: int
    status: str
    reasons: List[str]


def _empty_ratio(text: str) -> float:
    """Ratio de lignes vides (ou quasi vides)"""
    lines = [l.strip() for l in text.splitlines()]
    if not lines:
        return 1.0
    empty = sum(1 for l in lines if len(l) <= 1)
    return empty / len(lines)


def _count_weird_symbols(text: str) -> int:
    """Compter des symboles suspects (souvent OCR mauvais)"""
    return len(re.findall(r"[�■□◼◻️]", text))


def _looks_like_garbled(text: str) -> bool:
    # beaucoup de caractères bizarres ou trop peu de mots
    words = re.findall(r"\b\w+\b", text)
    if len(words) < 30 and len(text) > 300:
        return True
    if _count_weird_symbols(text) > 10:
        return True
    return False


def _has_many_numbers(text: str) -> bool:
    nums = re.findall(r"\b\d+(?:[.,]\d+)?\b", text)
    words = re.findall(r"\b[a-zA-ZÀ-ÿ]+\b", text)
    if len(words) == 0:
        return True
    return (len(nums) / max(1, len(words))) > 0.8


def evaluate_pdf(pdf_path: Path, min_text_chars: int = 120) -> List[PageQuality]:
    doc = fitz.open(str(pdf_path))

    # tables par page
    tables = extract_tables_pdfplumber(pdf_path)
    tables_by_page: Dict[int, int] = {}
    for t in tables:
        tables_by_page[t.page] = tables_by_page.get(t.page, 0) + 1

    results: List[PageQuality] = []

    for i, page in enumerate(doc, start=1):
        text = (page.get_text("text") or "").strip()
        tlen = len(text)
        er = _empty_ratio(text)
        has_tables = tables_by_page.get(i, 0) > 0

        score = 100
        reasons: List[str] = []

        # règles
        if tlen < min_text_chars:
            score -= 40
            reasons.append("Texte trop court → page possiblement scannée (OCR recommandé)")

        if er > 0.40:
            score -= 15
            reasons.append("Beaucoup de lignes vides → extraction PDF peut être cassée")

        if _looks_like_garbled(text):
            score -= 20
            reasons.append("Texte suspect (OCR/encodage)")

        # pages très techniques (beaucoup de chiffres) : pas forcément mauvais, mais segmentation à adapter
        if _has_many_numbers(text):
            score -= 5
            reasons.append("Beaucoup de nombres → mieux de traiter comme table/fiche technique")

        # Bonus si tables présentes (souvent utile)
        if has_tables:
            score += 5
            reasons.append("Tableaux détectés (bonus)")

        score = max(0, min(100, score))

        if score >= 80:
            status = "OK"
        elif score >= 60:
            status = "MOYEN"
        else:
            status = "A_REVOIR"

        results.append(PageQuality(i, tlen, er, has_tables, score, status, reasons))

    doc.close()
    return results


def print_report(results: List[PageQuality]):
    print("\n=== RAPPORT QUALITÉ EXTRACTION ===\n")
    ok = sum(1 for r in results if r.status == "OK")
    total = len(results)
    avg = sum(r.score for r in results) / max(1, total)

    print(f"Pages: {total} | OK: {ok} | Score moyen: {avg:.1f}%\n")

    for r in results:
        print(f"[Page {r.page:02d}] {r.status} | score={r.score}% | text_len={r.text_len} | empty_ratio={r.empty_ratio:.2f} | tables={r.has_tables}")
        for reason in r.reasons[:3]:
            print(f"   - {reason}")
        print()


if __name__ == "__main__":
    # ✅ Change le chemin si besoin
    pdf = Path("data/raw/CCTP-Marché-n¯-2022-02-00-Villa-Arson.pdf")
    res = evaluate_pdf(pdf)
    print_report(res)