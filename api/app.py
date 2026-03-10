# api/app.py

# os : gestion des chemins et suppression de fichiers temporaires
import os

# shutil : copie du fichier uploadé vers un fichier temporaire
import shutil

# traceback : afficher l’erreur complète pour debug
import traceback

# FastAPI : framework API
from fastapi import FastAPI, UploadFile, File

# JSONResponse : retourner un JSON d’erreur propre
from fastapi.responses import JSONResponse

# fonction principale d’extraction avec pipeline à 3 niveaux
from llm.gemini_service import extract_requirements

# service de classification final SVM + TF-IDF
from src.classify.svm_service import predict_labels


# =========================
# Création de l'application FastAPI
# =========================
app = FastAPI(title="SmartAO AI Service")

# dossier temporaire où les fichiers uploadés seront stockés
TMP_DIR = "temp_uploads"

# créer le dossier s'il n'existe pas
os.makedirs(TMP_DIR, exist_ok=True)


# =========================
# Endpoint de santé
# =========================
@app.get("/health")
def health():
    """
    Endpoint simple pour vérifier si l’API tourne bien.
    """
    return {"status": "ok"}


# =========================
# Endpoint principal d’analyse
# =========================
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """
    Pipeline final :
      1) Sauvegarde temporaire du fichier
      2) Extraction des exigences avec 3 niveaux :
            - Gemini direct sur fichier
            - fallback local texte + Gemini
            - fallback local total
      3) Si la source est Gemini / hybride :
            classification FR/NFR via SVM + TF-IDF
         Si la source est fallback local total :
            les labels FR/NFR sont déjà présents
      4) Retour JSON final
    """

    # nom du fichier uploadé
    filename = file.filename or "uploaded_file"

    # chemin du fichier temporaire
    file_path = os.path.join(TMP_DIR, filename)

    try:
        # =========================
        # 1) Sauvegarde temporaire du fichier
        # =========================
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # =========================
        # 2) Extraction des exigences
        # =========================
        extracted = extract_requirements(file_path)

        # source de l'extraction :
        # gemini_file / fallback_text_gemini / fallback_local_total
        source_global = extracted.get("source", "unknown")

        # liste des exigences extraites
        reqs = extracted.get("requirements", [])

        # si aucune exigence trouvée
        if not reqs:
            return {"source": source_global, "requirements": []}

        # liste finale à retourner
        out_requirements = []

        # =========================
        # Cas 1 : fallback local total
        # =========================
        # Ici le niveau 3 a déjà fait :
        # - extraction locale
        # - détection des exigences
        # - classification FR/NFR
        # donc on récupère directement le label
        if source_global == "fallback_local_total":
            for r in reqs:
                out_requirements.append({
                    "id": r.get("id"),
                    "text": r.get("text"),
                    "type": r.get("label"),              # FR / NFR
                    "status": "A_VERIFIER",              # statut par défaut
                    "confidence_llm": r.get("confidence"),
                    "evidence_snippet": r.get("evidence_snippet"),
                    "source": source_global
                })

            return {
                "source": source_global,
                "requirements": out_requirements
            }

        # =========================
        # Cas 2 : Gemini ou fallback hybride
        # =========================
        # Ici Gemini a seulement extrait les exigences
        # il faut maintenant classifier FR/NFR avec le modèle SVM
        texts = [str(r.get("text", "") or "") for r in reqs]

        # prédiction FR/NFR
        labels = predict_labels(texts)

        # sécurité : si tailles différentes
        n = min(len(reqs), len(labels))
        reqs = reqs[:n]
        labels = labels[:n]

        # construire la sortie finale
        for r, label in zip(reqs, labels):
            out_requirements.append({
                "id": r.get("id"),
                "text": r.get("text"),
                "type": label,                         # FR / NFR
                "status": "A_VERIFIER",
                "confidence_llm": r.get("confidence"),
                "evidence_snippet": r.get("evidence_snippet"),
                "source": source_global
            })

        return {
            "source": source_global,
            "requirements": out_requirements
        }

    except Exception as e:
        # =========================
        # Gestion des erreurs
        # =========================
        tb = traceback.format_exc()

        print("\n========== FASTAPI ERROR (/analyze) ==========")
        print("ERROR:", str(e))
        print(tb)
        print("=============================================\n")

        # retour JSON d'erreur
        return JSONResponse(
            status_code=500,
            content={"error": str(e), "traceback": tb}
        )

    finally:
        # =========================
        # Nettoyage du fichier temporaire
        # =========================
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception:
            pass