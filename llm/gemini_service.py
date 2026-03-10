# llm/gemini_service.py

# os : lire les variables d'environnement (.env)
import os

# json : parser la réponse JSON renvoyée par Gemini
import json

# re : expressions régulières pour nettoyer / filtrer les exigences
import re

# importlib : permet d'importer dynamiquement les extracteurs locaux
import importlib

# typing : pour typer les listes et dictionnaires
from typing import List, Dict

# charger automatiquement les variables du fichier .env
from dotenv import load_dotenv

# SDK Google Gemini
from google import genai



# =========================
# Chargement de la config
# =========================

# charge les variables depuis IA/.env
load_dotenv()

# clé API Gemini
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# modèle Gemini à utiliser
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "models/gemini-2.5-flash")

# si la clé API n'existe pas, on arrête immédiatement
if not GEMINI_API_KEY:
    raise RuntimeError("❌ GEMINI_API_KEY manquant. Ajoute-le dans IA/.env")

# création du client Gemini
client = genai.Client(api_key=GEMINI_API_KEY)


# =========================
# Prompt d'extraction
# =========================

# prompt envoyé à Gemini pour lui demander d'extraire uniquement les exigences
PROMPT_REQUIREMENTS = """
Tu es un assistant spécialisé en analyse d’appels d’offres (AO).
Objectif: extraire UNIQUEMENT les exigences OBLIGATOIRES (contraintes, obligations, livrables, critères, délais, normes, pénalités, documents à fournir).

Ne retourne PAS:
- contexte général, historique, description
- références légales si elles ne contiennent pas d’obligation concrète
- titres, sommaire, en-têtes/pieds de page
- phrases informatives sans contrainte

Une exigence obligatoire doit contenir au moins:
- un verbe d’obligation ("doit", "devra", "obligatoire", "exigé", "tenu de", "sera soumis à", "il est demandé de")
OU
- une contrainte mesurable (délai, date, norme, certification, montant, format de livrable, condition)

Règles:
1) N’invente rien.
2) Garde le texte proche du document.
3) 1 exigence = 1 phrase (coupe si trop long).
4) Déduplique.
5) Si incertain, confidence faible.

Retourne UNIQUEMENT un JSON strict:

{
  "requirements": [
    { "id": 1, "text": "...", "evidence_snippet": "...", "confidence": 0.0 }
  ]
}

- evidence_snippet: extrait exact (max 20 mots)
- confidence entre 0 et 1
"""


# =========================
# Parser JSON sécurisé
# =========================

def _safe_json_load(text: str) -> dict:
    """
    Gemini peut parfois renvoyer du texte avant ou après le JSON.
    Cette fonction récupère la première structure {...} puis la parse en JSON.
    """
    text = (text or "").strip()

    # trouver la première accolade ouvrante
    start = text.find("{")

    # trouver la dernière accolade fermante
    end = text.rfind("}")

    # si aucun JSON détecté
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Réponse Gemini non-JSON (aucun objet {...} détecté).")

    # parser la sous-chaîne JSON
    return json.loads(text[start:end + 1])


# =========================
# Détection du MIME type
# =========================

def _guess_mime(file_path: str) -> str:
    """
    Détermine automatiquement le type MIME du fichier
    pour l'envoyer correctement à Gemini.
    """
    p = file_path.lower()

    if p.endswith(".pdf"):
        return "application/pdf"

    if p.endswith(".docx"):
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    if p.endswith(".png"):
        return "image/png"

    if p.endswith(".jpg") or p.endswith(".jpeg"):
        return "image/jpeg"

    # type générique si extension inconnue
    return "application/octet-stream"


# =========================
# Nettoyage des exigences extraites
# =========================

def postprocess_requirements(reqs: List[Dict]) -> List[Dict]:
    """
    Nettoyage local après Gemini :
    - suppression des textes vides
    - normalisation des espaces
    - filtrage de certaines phrases non actionnables
    - suppression des doublons
    - renumérotation des ids
    """
    cleaned: List[Dict] = []
    seen = set()

    # expressions à ignorer si elles ne portent pas une obligation concrète
    blacklist_patterns = [
        r"code de la commande publique",
        r"ordonnance n°",
        r"article\s+[a-z0-9]+\b",
        r"marché\s+(est\s+)?soumis",
        r"règles de la commande publique",
    ]

    for r in reqs:
        # récupérer le texte de l'exigence
        text = (r.get("text") or "").strip()

        # ignorer si vide
        if not text:
            continue

        # normaliser les espaces
        text = re.sub(r"\s+", " ", text)
        t_low = text.lower()

        # si phrase de contexte général sans vraie obligation -> ignorer
        if any(re.search(p, t_low) for p in blacklist_patterns):
            if not any(k in t_low for k in ["doit", "devra", "obligatoire", "exigé", "tenu", "il est demandé"]):
                continue

        # déduplication simple
        if t_low in seen:
            continue
        seen.add(t_low)

        # conserver la structure utile
        cleaned.append({
            "id": r.get("id"),
            "text": text,
            "evidence_snippet": r.get("evidence_snippet"),
            "confidence": r.get("confidence", 0.0),
        })

    # renuméroter les exigences de 1 à N
    for i, r in enumerate(cleaned, start=1):
        r["id"] = i

    return cleaned


# =========================
# Appel dynamique d'un extracteur local
# =========================

def _call_first_existing(module_path: str, candidates: List[str], file_path: str) -> str:
    """
    Importe un module dynamiquement puis appelle
    la première fonction existante trouvée dans la liste candidates.
    """
    mod = importlib.import_module(module_path)

    for fn_name in candidates:
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            return fn(file_path)

    raise RuntimeError(
        f"Aucune fonction trouvée dans {module_path}.\n"
        f"Fonctions testées: {candidates}"
    )


# =========================
# Extraction locale brute du texte
# =========================

def classic_extract_text(file_path: str) -> str:
    """
    Extraction locale du texte du document :
    - PDF
    - DOCX
    - image

    Cette fonction ne classe rien.
    Elle ne fait qu'extraire le texte brut.
    """
    ext = file_path.lower().split(".")[-1]

    try:
        # cas PDF
        if ext == "pdf":
            return _call_first_existing(
                "src.extract.pdf_extractor",
                ["extract_pdf_smart", "extract_text_from_pdf", "extract_pdf_text", "extract_text", "pdf_to_text"],
                file_path
            )

        # cas DOCX
        if ext == "docx":
            return _call_first_existing(
                "src.extract.docx_extractor",
                ["extract_docx_smart", "extract_text_from_docx", "extract_docx_text", "extract_text", "docx_to_text"],
                file_path
            )

        # cas image
        if ext in ["png", "jpg", "jpeg", "webp"]:
            mod = importlib.import_module("src.extract.ocr_extractor")
            ocr_bytes = getattr(mod, "ocr_bytes", None)

            if not callable(ocr_bytes):
                raise RuntimeError("Fonction ocr_bytes introuvable dans src.extract.ocr_extractor")

            with open(file_path, "rb") as f:
                return ocr_bytes(f.read())

    except Exception as e:
        raise RuntimeError(f"Classic extraction failed: {e}")

    raise RuntimeError(f"Unsupported file type for fallback: .{ext}")


# =========================
# Niveau 1 : Gemini direct sur fichier
# =========================

def gemini_extract_requirements_from_file(file_path: str) -> List[Dict]:
    """
    Envoie directement le fichier brut à Gemini
    pour lui demander d'extraire les exigences.
    """
    mime = _guess_mime(file_path)

    # lire le fichier en binaire
    with open(file_path, "rb") as f:
        data = f.read()

    # appel Gemini avec le prompt + le fichier
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            {"text": PROMPT_REQUIREMENTS},
            {"inline_data": {"mime_type": mime, "data": data}},
        ],
    )

    # parser la réponse JSON
    parsed = _safe_json_load(resp.text)
    reqs = parsed.get("requirements", [])

    # vérifier le format
    if not isinstance(reqs, list):
        raise ValueError("Format JSON invalide: 'requirements' n'est pas une liste.")

    # nettoyage local
    return postprocess_requirements(reqs)


# =========================
# Niveau 2 : texte local + Gemini
# =========================

def gemini_extract_requirements_from_text(raw_text: str) -> List[Dict]:
    """
    Envoie à Gemini un texte déjà extrait localement
    pour lui demander d'en sortir les exigences.
    """
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[{"text": PROMPT_REQUIREMENTS + "\n\nCONTENU:\n" + (raw_text or "")}],
    )

    parsed = _safe_json_load(resp.text)
    reqs = parsed.get("requirements", [])

    if not isinstance(reqs, list):
        raise ValueError("Format JSON invalide: 'requirements' n'est pas une liste.")

    return postprocess_requirements(reqs)


# =========================
# Pipeline global à 3 niveaux
# =========================

def extract_requirements(file_path: str) -> dict:
    """
    Pipeline 3 niveaux :

    1) Gemini direct sur fichier
    2) Fallback hybride : extraction locale du texte + Gemini sur texte
    3) Fallback local total : extraction locale + segmentation + filtre exigence + SVM FR/NFR
    """

    # -------------------------
    # Niveau 1
    # -------------------------
    try:
        reqs = gemini_extract_requirements_from_file(file_path)
        return {"source": "gemini_file", "requirements": reqs}

    except Exception as e1:

        # -------------------------
        # Niveau 2
        # -------------------------
        try:
            raw_text = classic_extract_text(file_path)
            reqs = gemini_extract_requirements_from_text(raw_text)
            return {"source": "fallback_text_gemini", "requirements": reqs}

        except Exception as e2:

            # -------------------------
            # Niveau 3
            # -------------------------
            try:
                from src.fallback.local_requirement_pipeline import local_total_pipeline
                local_result = local_total_pipeline(file_path)
                return local_result

            except Exception as e3:
                raise RuntimeError(
                    "❌ Impossible d'extraire les exigences.\n"
                    f"- Niveau 1 (Gemini fichier) a échoué: {e1}\n"
                    f"- Niveau 2 (texte local + Gemini) a échoué: {e2}\n"
                    f"- Niveau 3 (fallback local total) a échoué: {e3}"
                )