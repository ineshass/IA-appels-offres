# ==========================================
# src/classify/logreg_service.py
# ==========================================
# Service de prédiction (production-ready):
# - charge TF-IDF + LogReg depuis models_export/*.pkl
# - expose predict_types(texts) -> ["fonctionnel"|"juridique"|"technique"]
# ==========================================

from pathlib import Path
import joblib
from typing import List

# Chemins vers les fichiers exportés par tfidf_logistic.py
VECTORIZER_PATH = Path("models_export/tfidf_vectorizer.pkl")
MODEL_PATH = Path("models_export/logreg_model.pkl")

# Vérifications claires (évite erreurs silencieuses)
if not VECTORIZER_PATH.exists():
    raise RuntimeError(
        f"❌ Vectorizer introuvable: {VECTORIZER_PATH}\n"
        "➡️ Lance d'abord: python src/classify/tfidf_logistic.py"
    )

if not MODEL_PATH.exists():
    raise RuntimeError(
        f"❌ Modèle introuvable: {MODEL_PATH}\n"
        "➡️ Lance d'abord: python src/classify/tfidf_logistic.py"
    )

# Charger une seule fois (important pour la performance)
_vectorizer = joblib.load(VECTORIZER_PATH)
_model = joblib.load(MODEL_PATH)


def predict_types(texts: List[str]) -> List[str]:
    """
    Prédit le type (label) pour chaque exigence.
    Input:  texts = ["...", "..."]
    Output: ["technique", "juridique", ...]
    """
    safe_texts = [str(t) if t is not None else "" for t in texts]
    X = _vectorizer.transform(safe_texts)
    preds = _model.predict(X)
    return preds.tolist()