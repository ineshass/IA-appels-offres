import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# =========================
# Load Train & Test
# =========================
TRAIN_CSV = Path("data/dataset/train.csv")
TEST_CSV = Path("data/dataset/test.csv")

train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)

X_train = train_df["text"].astype(str)
y_train = train_df["label"].astype(str)

X_test = test_df["text"].astype(str)
y_test = test_df["label"].astype(str)

labels = ["fonctionnel", "juridique", "technique"]

# =========================
# TF-IDF + Logistic Regression
# =========================
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=2000, class_weight="balanced")
model.fit(X_train_tfidf, y_train)
y_pred = model.predict(X_test_tfidf)

# =========================
# Metrics (exact)
# =========================
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy = {accuracy:.4f}")

report = classification_report(y_test, y_pred, labels=labels, output_dict=True, zero_division=0)
report_df = pd.DataFrame(report).T

# Keep only the 3 classes, with exact metrics
metrics_df = report_df.loc[labels, ["precision", "recall", "f1-score"]].copy()
metrics_df = metrics_df.round(3)

# =========================
# Confusion Matrix (counts + %)
# =========================
cm = confusion_matrix(y_test, y_pred, labels=labels)

# Normalisation par ligne (chaque ligne = 100% des vrais labels)
cm_row_sum = cm.sum(axis=1, keepdims=True)
cm_norm = np.divide(cm, cm_row_sum, where=cm_row_sum != 0)

# Annotation "count (percent%)"
annot = np.empty_like(cm).astype(object)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

# =========================
# Plot 1: Bar chart metrics with exact values
# =========================
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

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
            bar.get_x() + bar.get_width()/2,
            h + 0.02,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

add_bar_labels(b1)
add_bar_labels(b2)
add_bar_labels(b3)

# =========================
# Plot 2: Confusion Matrix (counts + %)
# =========================
ax1 = axes[1]
sns.heatmap(
    cm_norm,  # couleurs basées sur %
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

# Sauvegarde image unique pour ton rapport
plt.savefig("results_tfidf_logistic_clear.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# Optional: Print exact table in terminal (clean)
# =========================
print("\nMetrics par classe (valeurs exactes) :")
print(metrics_df)