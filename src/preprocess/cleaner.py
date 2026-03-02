import re


def remove_page_numbers(text: str) -> str:
    text = re.sub(r"\bpage\s*\d+\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"-{2,}\s*page\s*\d+\s*-{2,}", " ", text, flags=re.IGNORECASE)
    return text


def clean_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def remove_pdf_artifacts(text: str) -> str:
    # Lignes parasites type "--- ---", séparateurs, etc.
    text = re.sub(r"\n?-{2,}\s*-{2,}\n?", "\n", text)

    # "sur 10", "sur 29" (souvent en-têtes PDF)
    text = re.sub(r"\b(?:sur)\s+\d+\b", " ", text, flags=re.IGNORECASE)

    # Puces PDF bizarres (Word/PDF)
    text = text.replace("\uf0b7", "•")

    return text


# 🔹 pour segmentation (robuste + listes)
def clean_for_segmentation(text: str) -> str:
    if not text:
        return ""

    t = text
    t = t.replace("\r\n", "\n").replace("\r", "\n")

    # ✅ Recoller mots coupés par césure PDF : "éco-\nconception" -> "éco-conception"
    t = re.sub(r"(\w)-\n(\w)", r"\1-\2", t)

    # ✅ Single newline -> espace ; double newline -> paragraphe
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)

    t = remove_pdf_artifacts(t)
    t = remove_page_numbers(t)

    # Normaliser quelques puces en début de segment
    # On force une nouvelle ligne avant les puces pour faciliter la segmentation
    t = re.sub(r"\s*(?:•|●|▪|\-)\s+", "\n• ", t)

    t = clean_whitespace(t)
    return t


# 🔹 pour TF-IDF (plus agressif)
def clean_for_vectorization(text: str) -> str:
    if not text:
        return ""

    t = text.lower()
    t = remove_page_numbers(t)
    t = remove_pdf_artifacts(t)

    # Garder lettres FR + chiffres + ponctuation utile
    t = re.sub(r"[^a-z0-9àâäçéèêëîïôöùûüœæ\s\.\!\?\;\:\-]", " ", t, flags=re.IGNORECASE)

    t = clean_whitespace(t)
    return t