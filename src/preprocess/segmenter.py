import re
from typing import List

_ABBREVIATIONS = [
    "m.", "mme.", "dr.", "pr.", "mr.", "etc.", "cf.", "ex.", "n°", "art."
]

# Patterns pour détecter débuts de sous-sections / listes
_BULLET_START = r"(?:^|\n)\s*(?:•|●|▪|\-)\s+"
_ENUM_START = r"(?:^|\n)\s*(?:\d{1,2}[.)]|\d{1,2}\.\d{1,2}(?:\.\d+)?|uo\s*\d+(?:\.\d+)+)\s+"
_SMALL_LIST_MARK = r"(?:^|\n)\s*(?:o|–)\s+"  # souvent "o " dans CCTP

def _restore_abbrev(s: str) -> str:
    return s.replace("<DOT>", ".")

def segment_sentences(text: str) -> List[str]:
    """
    Segmentation optimisée AO/CCTP:
    - coupe sur fins de phrase . ! ?
    - coupe aussi sur listes à puces / énumérations
    - évite de casser sur ":" (souvent introduit une liste)
    - filtre fragments trop courts et blocs trop longs
    """

    if not text:
        return []

    t = text.strip()

    # Protéger abréviations
    for ab in _ABBREVIATIONS:
        t = re.sub(re.escape(ab), ab.replace(".", "<DOT>"), t, flags=re.IGNORECASE)

    # 1) Découper d'abord sur paragraphes / puces / enum
    # On insère un séparateur spécial avant chaque item de liste ou enum
    t = re.sub(_BULLET_START, "\n<SPLIT> ", t)
    t = re.sub(_ENUM_START, "\n<SPLIT> ", t, flags=re.IGNORECASE)
    t = re.sub(_SMALL_LIST_MARK, "\n<SPLIT> ", t, flags=re.IGNORECASE)

    chunks = [c.strip() for c in t.split("<SPLIT>") if c.strip()]

    sentences: List[str] = []

    for chunk in chunks:
        # 2) Dans chaque chunk, découpe sur fin de phrase réelle (. ! ?)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀÂÄÇÉÈÊËÎÏÔÖÙÛÜ0-9])", chunk)

        for p in parts:
            s = p.strip()
            if not s:
                continue

            s = _restore_abbrev(s)

            # ✅ filtres qualité
            # trop court -> bruit
            if len(s) < 40:
                continue

            # trop long -> paragraphe (mauvais pour classification)
            if len(s) > 500:
                # on tente de le re-découper sur ; (souvent liste inline)
                subparts = [x.strip() for x in re.split(r";\s+", s) if x.strip()]
                for sp in subparts:
                    sp = _restore_abbrev(sp)
                    if 40 <= len(sp) <= 500:
                        sentences.append(sp)
                continue

            sentences.append(s)

    return sentences