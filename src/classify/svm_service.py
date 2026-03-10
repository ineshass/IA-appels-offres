# src/classify/svm_service.py

# Path permet de gérer les chemins de fichiers proprement
from pathlib import Path

# typing permet de préciser les types de variables (bonne pratique)
from typing import List, Dict, Any

# joblib sert à charger les modèles sauvegardés (.pkl)
import joblib


# ===============================
# Chemins vers les fichiers du modèle
# ===============================

# vectorizer TF-IDF entraîné
VECTORIZER_PATH = Path("models_export/tfidf_vectorizer_svm_frnfr.pkl")

# modèle SVM entraîné
MODEL_PATH = Path("models_export/svm_frnfr.pkl")


# ===============================
# Vérification que les fichiers existent
# ===============================

# Si le vectorizer n'existe pas
# on arrête le programme avec un message clair
if not VECTORIZER_PATH.exists():
    raise RuntimeError(
        f"❌ Vectorizer introuvable: {VECTORIZER_PATH}\n"
        "➡️ Lance d'abord: python scripts/train_tfidf_svm.py"
    )

# Si le modèle n'existe pas
if not MODEL_PATH.exists():
    raise RuntimeError(
        f"❌ Modèle introuvable: {MODEL_PATH}\n"
        "➡️ Lance d'abord: python scripts/train_tfidf_svm.py"
    )


# ===============================
# Chargement du modèle
# ===============================

# Chargé une seule fois (important pour la performance)
# sinon le modèle serait rechargé à chaque requête API
_vectorizer = joblib.load(VECTORIZER_PATH)

# chargement du modèle SVM
_model = joblib.load(MODEL_PATH)


# ===============================
# Fonction principale de prédiction
# ===============================

def predict_labels(texts: List[str]) -> List[str]:
    """
    Prédit FR / NFR pour une liste de textes.
    """

    # sécurisation des textes
    # si un texte est None on le remplace par ""
    safe_texts = [str(t).strip() if t is not None else "" for t in texts]

    # transformation des textes en vecteurs TF-IDF
    X = _vectorizer.transform(safe_texts)

    # prédiction avec le modèle SVM
    preds = _model.predict(X)

    # conversion en liste Python
    return preds.tolist()


# ===============================
# Version avec score de confiance
# ===============================

def predict_labels_with_confidence(texts: List[str]) -> List[Dict[str, Any]]:
    """
    Retourne le label + un score approx si possible.
    LinearSVC n'a pas predict_proba,
    donc on utilise decision_function si disponible.
    """

    # sécurisation des textes
    safe_texts = [str(t).strip() if t is not None else "" for t in texts]

    # vectorisation TF-IDF
    X = _vectorizer.transform(safe_texts)

    # prédictions
    preds = _model.predict(X)

    # liste finale de sortie
    out = []

    # ===============================
    # Calcul approximatif de confiance
    # ===============================

    # LinearSVC n'a pas predict_proba
    # mais il peut avoir decision_function
    if hasattr(_model, "decision_function"):

        scores = _model.decision_function(X)

        # classification binaire → un score par phrase
        if len(getattr(scores, "shape", [])) == 1:

            for text, pred, score in zip(safe_texts, preds, scores):

                # transformation du score en pseudo-probabilité
                confidence = min(1.0, max(0.0, abs(float(score)) / 3.0))

                out.append({
                    "text": text,
                    "label": pred,
                    "confidence": round(confidence, 4)
                })

            return out


    # ===============================
    # Cas où on ne peut pas calculer de confiance
    # ===============================

    for text, pred in zip(safe_texts, preds):

        out.append({
            "text": text,
            "label": pred,
            "confidence": None
        })

    return out