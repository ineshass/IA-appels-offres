# ==========================================
# src/classify/tfidf_logistic.py
# ==========================================
# Objectif:
# 1) Charger train/test depuis data/dataset/
# 2) Entraîner TF-IDF + Logistic Regression
# 3) Évaluer (accuracy + report + confusion matrix)
# 4) Sauvegarder les artefacts pour l'intégration plateforme:
#    - models_export/tfidf_vectorizer.pkl
#    - models_export/logreg_model.pkl
#
# IMPORTANT:
# - L'entraînement se fait une seule fois (offline).
# - En production (dans ta plateforme), tu ne ré-entraînes pas.
#   Tu charges juste les .pkl et tu fais predict.
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# =========================
# 1) Load Train & Test
# =========================
TRAIN_CSV = Path("data/dataset/train.csv")
TEST_CSV = Path("data/dataset/test.csv")

train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)

# Les 3 classes de ton projet
labels = ["fonctionnel", "juridique", "technique"]

# (Optionnel mais conseillé) :
# si ton CSV contient d'autres labels ou du bruit, on filtre.
train_df = train_df[train_df["label"].isin(labels)].copy()
test_df = test_df[test_df["label"].isin(labels)].copy()

X_train = train_df["text"].astype(str)
y_train = train_df["label"].astype(str)

X_test = test_df["text"].astype(str)
y_test = test_df["label"].astype(str)


# =========================
# 2) TF-IDF + Logistic Regression
# =========================
# TF-IDF transforme les textes en vecteurs numériques
# ngram_range=(1,2) => mots seuls + bigrammes (souvent meilleur)
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

X_train_tfidf = vectorizer.fit_transform(X_train)   # fit sur train uniquement
X_test_tfidf = vectorizer.transform(X_test)         # transform sur test

# Logistic Regression pour classification multi-classes
# class_weight="balanced" => corrige déséquilibre de classes
model = LogisticRegression(max_iter=2000, class_weight="balanced")
model.fit(X_train_tfidf, y_train)

# Prédiction sur test
y_pred = model.predict(X_test_tfidf)


# =========================
# 3) Metrics (exact)
# =========================
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy (TF-IDF + LogReg) = {accuracy:.4f}")

# classification_report donne precision/recall/f1 par classe
report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0
)
report_df = pd.DataFrame(report).T

# Garder uniquement les 3 classes
metrics_df = report_df.loc[labels, ["precision", "recall", "f1-score"]].copy().round(3)


# =========================
# 4) Confusion Matrix (counts + % row)
# =========================
cm = confusion_matrix(y_test, y_pred, labels=labels)

# Normalisation par ligne (chaque ligne = 100% des vrais labels)
cm_row_sum = cm.sum(axis=1, keepdims=True)

# On initialise la sortie à 0 pour éviter le warning numpy
cm_norm = np.zeros_like(cm, dtype=float)
np.divide(cm, cm_row_sum, out=cm_norm, where=cm_row_sum != 0)

# Annotation : "count (percent%)"
annot = np.empty_like(cm).astype(object)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"


# =========================
# 5) Plots (bar chart + confusion matrix)
# =========================
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# ---- Plot 1: bar chart metrics
ax0 = axes[0]
x = np.arange(len(labels))
width = 0.25

prec = metrics_df["precision"].values
rec = metrics_df["recall"].values
f1 = metrics_df["f1-score"].values

b1 = ax0.bar(x - width, prec, width, label="precision")
b2 = ax0.bar(x, rec, width, label="recall")
b3 = ax0.bar(x + width, f1, width, label="f1-score")

ax0.set_title(f"Precision / Recall / F1-score (Accuracy={accuracy:.3f})")
ax0.set_ylabel("Score")
ax0.set_ylim(0, 1)
ax0.set_xticks(x)
ax0.set_xticklabels(labels)
ax0.legend()

# Afficher la valeur exacte sur chaque barre
def add_bar_labels(bars):
    for bar in bars:
        h = bar.get_height()
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.02,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

add_bar_labels(b1)
add_bar_labels(b2)
add_bar_labels(b3)

# ---- Plot 2: Confusion Matrix (count + row %)
ax1 = axes[1]
sns.heatmap(
    cm_norm,
    annot=annot, fmt="",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels,
    cbar=True,
    ax=ax1
)

ax1.set_title("Confusion Matrix (count + row %)")
ax1.set_xlabel("Predicted")
ax1.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("results_tfidf_logistic_clear.png", dpi=300, bbox_inches="tight")
plt.show()


# =========================
# 6) Print metrics table
# =========================
print("\n📌 Metrics par classe (valeurs exactes) :")
print(metrics_df)


# =========================
# 7) EXPORT .pkl (pour integration plateforme)
# =========================
# On sauvegarde le TF-IDF et le modèle une fois.
# Ensuite, dans ta plateforme:
# - tu charges ces fichiers
# - tu fais predict() sur les exigences extraites par Gemini
OUT_DIR = Path("models_export")
OUT_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(vectorizer, OUT_DIR / "tfidf_vectorizer.pkl")
joblib.dump(model, OUT_DIR / "logreg_model.pkl")

print("\n✅ Export terminé:")
print(" - models_export/tfidf_vectorizer.pkl")
print(" - models_export/logreg_model.pkl")