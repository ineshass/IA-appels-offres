# src/fallback/local_requirement_pipeline.py

# Path permet de gérer les chemins de fichiers
from pathlib import Path

# typing pour définir les types des variables
from typing import List, Dict

# modules internes du projet
from src.preprocess.cleaner import clean_for_segmentation
from src.preprocess.segmenter import segment_sentences
from src.classify.svm_service import predict_labels

# extraction texte locale (pdf/docx/image)
from llm.gemini_service import classic_extract_text
# =========================
# Mots clés d'exigences
# =========================
# Liste de mots souvent présents dans les exigences
REQUIREMENT_KEYWORDS = [
    "doit", "devra", "obligatoire", "exigé", "exigée", "exigées",
    "tenu de", "sera", "seront", "il est demandé", "il est requis",
    "dans un délai", "au plus tard", "date limite", "conformément",
    "certification", "norme", "livrable", "documentation", "rapport",
    "sécurité", "performance", "temps de réponse", "maintenance",
    "support", "formation", "mise en production", "hébergement",
]


# =========================
# Détection simple d'exigence
# =========================
def looks_like_requirement(text: str) -> bool:
    """
    Heuristique simple pour filtrer les phrases qui ressemblent à des exigences.
    """

    # nettoyage
    s = (text or "").strip()

    # phrases trop courtes = bruit
    if len(s) < 25:
        return False

    # mise en minuscule
    low = s.lower()

    # vérifie si la phrase contient un mot clé d'exigence
    return any(k in low for k in REQUIREMENT_KEYWORDS)


# =========================
# Extraction locale des exigences
# =========================
def local_extract_requirement_sentences(file_path: str) -> List[str]:
    """
    Fallback local total :
    - extraction locale du texte
    - nettoyage
    - segmentation
    - filtrage des phrases d'exigence
    """

    # extraction du texte brut du document
    raw_text = classic_extract_text(file_path)

    # si aucun texte trouvé
    if not raw_text or not raw_text.strip():
        return []

    # nettoyage du texte pour segmentation
    cleaned = clean_for_segmentation(raw_text)

    # découpage en phrases
    sentences = segment_sentences(cleaned)

    req_sentences = []
    seen = set()

    # boucle sur toutes les phrases
    for s in sentences:

        s = (s or "").strip()
        if not s:
            continue

        # garder seulement les phrases ressemblant à une exigence
        if not looks_like_requirement(s):
            continue

        # supprimer les doublons
        key = s.lower()
        if key in seen:
            continue

        seen.add(key)

        req_sentences.append(s)

    return req_sentences


# =========================
# Pipeline fallback complet
# =========================
def local_total_pipeline(file_path: str) -> Dict:
    """
    Niveau 3 :
    - extraction locale totale
    - phrases d'exigence locales
    - classification SVM FR/NFR
    """

    # extraction des phrases d'exigence
    req_sentences = local_extract_requirement_sentences(file_path)

    # si aucune exigence trouvée
    if not req_sentences:
        return {
            "source": "fallback_local_total",
            "requirements": []
        }

    # classification FR/NFR avec le modèle SVM
    labels = predict_labels(req_sentences)

    requirements = []

    # construction du résultat final
    for i, (text, label) in enumerate(zip(req_sentences, labels), start=1):

        requirements.append({
            "id": i,
            "text": text,
            "label": label,                # FR / NFR
            "confidence": None,            # pas de score LLM
            "evidence_snippet": None,
        })

    # résultat final du pipeline
    return {
        "source": "fallback_local_total",
        "requirements": requirements
    }