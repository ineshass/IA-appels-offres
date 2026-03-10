# pipeline_extract_classify.py

# Path permet de gérer les chemins de fichiers
from pathlib import Path

# csv permet d’exporter les résultats dans un fichier CSV
import csv

# fonction principale d’extraction (Gemini + fallback)
from llm.gemini_service import extract_requirements

# modèle final de classification FR/NFR
from src.classify.svm_service import predict_labels


# =========================
# Chemin du fichier à analyser
# =========================
PDF_PATH = Path("data/raw/cctp3.pdf")


def main():

    # =========================
    # 1) Extraction des exigences
    # =========================

    # appelle le pipeline intelligent
    res = extract_requirements(str(PDF_PATH))

    # liste des exigences extraites
    reqs = res["requirements"]

    # afficher la source utilisée
    print("SOURCE:", res["source"])

    # afficher le nombre d'exigences
    print("NBR:", len(reqs))

    # liste finale pour l’export CSV
    rows = []

    # =========================
    # 2) Cas fallback local total
    # =========================

    # Dans ce cas :
    # - extraction locale
    # - filtrage exigences
    # - classification SVM
    # sont déjà faits dans le pipeline

    if res["source"] == "fallback_local_total":

        for r in reqs:
            rows.append({
                "id": r["id"],                          # identifiant
                "text": r["text"],                      # exigence
                "type": r["label"],                     # FR / NFR
                "status": "A_VERIFIER",                 # statut initial
                "confidence_llm": r.get("confidence"),  # confiance LLM
                "evidence_snippet": r.get("evidence_snippet"),
                "source": res["source"],                # origine extraction
            })

    # =========================
    # 3) Cas Gemini / hybride
    # =========================

    # Ici Gemini a seulement extrait les exigences
    # il faut encore classifier FR/NFR avec SVM

    else:

        # récupérer tous les textes
        texts = [r["text"] for r in reqs]

        # prédire FR / NFR
        labels = predict_labels(texts)

        # associer chaque label à son exigence
        for r, lbl in zip(reqs, labels):
            rows.append({
                "id": r["id"],
                "text": r["text"],
                "type": lbl,                           # FR / NFR
                "status": "A_VERIFIER",
                "confidence_llm": r.get("confidence", 0.0),
                "evidence_snippet": r.get("evidence_snippet", ""),
                "source": res["source"],
            })

    # =========================
    # 4) Aperçu console
    # =========================

    print("\n--- APERÇU (10 premières lignes) ---")

    for row in rows[:10]:
        print(f'{row["id"]:03d} | {row["type"]:4s} | {row["text"]}')

    # =========================
    # 5) Export CSV
    # =========================

    out_csv = Path("requirements_classified.csv")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:

        w = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "text",
                "type",
                "status",
                "confidence_llm",
                "evidence_snippet",
                "source"
            ]
        )

        # écrire l’en-tête
        w.writeheader()

        # écrire les lignes
        w.writerows(rows)

    print(f"\n✅ Export CSV -> {out_csv}")


# =========================
# Point d’entrée du script
# =========================

if __name__ == "__main__":
    main()