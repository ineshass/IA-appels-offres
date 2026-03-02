from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Any

import pdfplumber
import pandas as pd


@dataclass
class ExtractedTable:
    page: int
    rows: List[List[str]]
    text_flat: str
    csv: str


def _clean_cell(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).replace("\u00a0", " ").replace("\ufeff", " ").strip()
    return " ".join(s.split())


def _table_to_text(rows: List[List[str]]) -> str:
    lines = []
    for r in rows:
        r = [_clean_cell(c) for c in r]
        if any(c for c in r):
            lines.append(" | ".join(r))
    return "\n".join(lines).strip()


def _table_to_csv(rows: List[List[str]]) -> str:
    df = pd.DataFrame(rows).fillna("")
    return df.to_csv(index=False, header=False)


def extract_tables_pdfplumber(pdf_path: Path, min_cells: int = 6) -> List[ExtractedTable]:
    out: List[ExtractedTable] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for pi, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables() or []
            for t in tables:
                if not t:
                    continue
                rows = [[_clean_cell(c) for c in row] for row in t]
                non_empty = sum(1 for row in rows for c in row if c)
                if non_empty < min_cells:
                    continue

                out.append(
                    ExtractedTable(
                        page=pi,
                        rows=rows,
                        text_flat=_table_to_text(rows),
                        csv=_table_to_csv(rows),
                    )
                )
    return out