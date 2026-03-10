# scripts/train_tfidf_svm.py

# bibliothèque pour sauvegarder les métriques au format JSON
import json

# permet de gérer les chemins de fichiers proprement
from pathlib import Path

# permet de sauvegarder le modèle et le vectorizer entraînés
import joblib

# bibliothèque pour manipuler des tableaux numériques
import numpy as np

# bibliothèque pour lire et manipuler les fichiers CSV
import pandas as pd

# bibliothèque pour générer les graphiques
import matplotlib.pyplot as plt

# transforme le texte en vecteurs numériques TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer

# métriques d’évaluation du modèle
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# modèle SVM linéaire pour classification de texte
from sklearn.svm import LinearSVC


# =========================
# Chemins des fichiers
# =========================

# fichier d'entraînement généré par le script split_dataset.py
TRAIN_CSV = Path("data/dataset/train.csv")

# fichier de test généré par le script split_dataset.py
TEST_CSV = Path("data/dataset/test.csv")

# dossier où seront sauvegardés le modèle entraîné et le vectorizer
EXPORT_DIR = Path("models_export")
EXPORT_DIR.mkdir(exist_ok=True)  # crée le dossier s'il n'existe pas

# dossier où seront sauvegardés les résultats (json + image)
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)  # crée le dossier s'il n'existe pas

# ordre des classes à utiliser dans l’évaluation
LABELS = ["FR", "NFR"]


# ==========================================================
# Fonction pour tracer :
# 1) les métriques precision / recall / f1-score
# 2) la matrice de confusion
# ==========================================================
def plot_metrics_and_confusion(metrics_df, cm, accuracy, out_path):
    """
    metrics_df : dataframe contenant precision, recall et f1-score pour FR et NFR
    cm         : matrice de confusion
    accuracy   : accuracy globale du modèle
    out_path   : chemin où sauvegarder l'image finale
    """

    # création d'une figure avec 2 graphiques côte à côte
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ======================================================
    # Graphique 1 : bar chart des métriques
    # ======================================================
    ax0 = axes[0]

    # positions des classes sur l'axe x
    x = np.arange(len(LABELS))

    # largeur de chaque barre
    width = 0.25

    # récupération des valeurs depuis le dataframe
    prec = metrics_df["precision"].values
    rec = metrics_df["recall"].values
    f1 = metrics_df["f1-score"].values

    # création des barres pour chaque métrique
    b1 = ax0.bar(x - width, prec, width, label="precision")
    b2 = ax0.bar(x, rec, width, label="recall")
    b3 = ax0.bar(x + width, f1, width, label="f1-score")

    # titre du graphique avec l’accuracy globale
    ax0.set_title(f"SVM - Metrics (Acc={accuracy:.3f})")

    # nom de l’axe y
    ax0.set_ylabel("Score")

    # bornes de l’axe y entre 0 et 1
    ax0.set_ylim(0, 1)

    # affichage des positions et noms des classes
    ax0.set_xticks(x)
    ax0.set_xticklabels(LABELS)

    # affichage de la légende
    ax0.legend()

    # ajout des valeurs numériques au-dessus des barres
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax0.text(
                bar.get_x() + bar.get_width() / 2,  # position x du texte
                h + 0.02,                           # position y légèrement au-dessus
                f"{h:.3f}",                         # texte affiché avec 3 décimales
                ha="center",
                va="bottom",
                fontsize=9
            )

    # ======================================================
    # Graphique 2 : matrice de confusion
    # ======================================================
    ax1 = axes[1]

    # somme des lignes pour calculer les pourcentages par classe réelle
    cm_row_sum = cm.sum(axis=1, keepdims=True)

    # normalisation ligne par ligne pour obtenir les pourcentages
    cm_norm = np.divide(cm, cm_row_sum, where=cm_row_sum != 0)

    # affichage visuel de la matrice
    im = ax1.imshow(cm_norm, cmap="YlGnBu")
    # titres et labels
    ax1.set_title("Confusion Matrix (row %)")
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("Actual")

    # positions des classes
    ax1.set_xticks(range(len(LABELS)))
    ax1.set_yticks(range(len(LABELS)))

    # noms des classes
    ax1.set_xticklabels(LABELS)
    ax1.set_yticklabels(LABELS)

    # affichage des valeurs dans chaque case :
    # nombre brut + pourcentage
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            txt = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"
            ax1.text(j, i, txt, ha="center", va="center")

    # barre de couleur à droite de la matrice
    fig.colorbar(im, ax=ax1)

    # ajustement automatique des espaces
    plt.tight_layout()

    # sauvegarde de l'image en haute qualité
    plt.savefig(out_path, dpi=300, bbox_inches="tight")

    # affichage de la figure
    plt.show()


# ==========================================
# Fonction principale du script
# ==========================================
def main():

    # lecture des fichiers train et test
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    # séparation des données d'entraînement :
    # X = texte des exigences
    # y = label FR ou NFR
    X_train = train_df["text"].astype(str)
    y_train = train_df["label"].astype(str)

    # séparation des données de test
    X_test = test_df["text"].astype(str)
    y_test = test_df["label"].astype(str)

    # ======================================================
    # Création du vectorizer TF-IDF
    # ======================================================
    vectorizer = TfidfVectorizer(
        max_features=5000,   # limite à 5000 termes les plus utiles
        ngram_range=(1, 2),  # utilise unigrammes et bigrammes
        lowercase=True       # convertit tout en minuscules
    )

    # apprentissage du vocabulaire TF-IDF uniquement sur train
    # très important pour éviter la fuite d'information (data leakage)
    X_train_tfidf = vectorizer.fit_transform(X_train)

    # transformation du test avec le vocabulaire appris sur train
    X_test_tfidf = vectorizer.transform(X_test)

    # ======================================================
    # Création et entraînement du modèle SVM
    # ======================================================
    model = LinearSVC(class_weight="balanced")

    # class_weight="balanced" aide si les classes ne sont pas parfaitement équilibrées

    # entraînement du modèle sur les vecteurs TF-IDF du train
    model.fit(X_train_tfidf, y_train)

    # prédiction sur le jeu de test
    y_pred = model.predict(X_test_tfidf)

    # ======================================================
    # Évaluation du modèle
    # ======================================================

    # calcul de l’accuracy globale
    accuracy = accuracy_score(y_test, y_pred)

    # affichage de l’accuracy dans le terminal
    print(f"Accuracy (SVM) = {accuracy:.4f}\n")

    # affichage du rapport de classification complet
    # precision, recall, f1-score, support
    print(classification_report(y_test, y_pred, labels=LABELS, zero_division=0))

    # génération du rapport sous forme de dictionnaire
    # utile pour le convertir ensuite en dataframe
    report = classification_report(
        y_test,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0
    )

    # conversion du dictionnaire en dataframe pandas
    report_df = pd.DataFrame(report).T

    # récupération uniquement des métriques utiles pour FR et NFR
    metrics_df = report_df.loc[LABELS, ["precision", "recall", "f1-score"]].round(4)

    # calcul de la matrice de confusion
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)

    # ======================================================
    # Sauvegarde du modèle et du vectorizer
    # ======================================================

    # sauvegarde du vectorizer TF-IDF
    joblib.dump(vectorizer, EXPORT_DIR / "tfidf_vectorizer_svm_frnfr.pkl")

    # sauvegarde du modèle SVM entraîné
    joblib.dump(model, EXPORT_DIR / "svm_frnfr.pkl")

    # ======================================================
    # Sauvegarde des métriques dans un fichier JSON
    # ======================================================
    with open(RESULTS_DIR / "svm_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "model": "SVM",
            "accuracy": float(accuracy),

            # métriques pour la classe FR
            "FR_precision": float(metrics_df.loc["FR", "precision"]),
            "FR_recall": float(metrics_df.loc["FR", "recall"]),
            "FR_f1": float(metrics_df.loc["FR", "f1-score"]),

            # métriques pour la classe NFR
            "NFR_precision": float(metrics_df.loc["NFR", "precision"]),
            "NFR_recall": float(metrics_df.loc["NFR", "recall"]),
            "NFR_f1": float(metrics_df.loc["NFR", "f1-score"]),

            # moyennes globales
            "macro_f1": float(report_df.loc["macro avg", "f1-score"]),
            "weighted_f1": float(report_df.loc["weighted avg", "f1-score"]),
        }, f, ensure_ascii=False, indent=2)

    # ======================================================
    # Génération et sauvegarde du graphique final
    # ======================================================
    plot_metrics_and_confusion(
        metrics_df,
        cm,
        accuracy,
        RESULTS_DIR / "svm_results.png"
    )

    # ======================================================
    # Affichage des fichiers générés
    # ======================================================
    print("\n✅ Saved:")
    print(" - models_export/tfidf_vectorizer_svm_frnfr.pkl")
    print(" - models_export/svm_frnfr.pkl")
    print(" - results/svm_metrics.json")
    print(" - results/svm_results.png")


# point d’entrée du script
# ce bloc s’exécute seulement si on lance directement ce fichier
if __name__ == "__main__":
    main()