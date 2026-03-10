# scripts/train_camembert_frnfr.py

# bibliothèque pour sauvegarder les métriques en format JSON
import json

# gestion des chemins de fichiers
from pathlib import Path

# bibliothèques pour manipulation de données
import numpy as np
import pandas as pd

# bibliothèque pour créer des graphiques
import matplotlib.pyplot as plt

# structure de dataset utilisée par HuggingFace
from datasets import Dataset

# métriques d’évaluation
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# modules HuggingFace pour NLP avec Transformers
from transformers import (
    AutoTokenizer,                         # tokenisation du texte
    AutoModelForSequenceClassification,    # modèle de classification
    TrainingArguments,                     # paramètres d'entraînement
    Trainer,                               # gestion de l'entraînement
    DataCollatorWithPadding,               # padding automatique
    set_seed,                              # reproductibilité
)

# fixer la seed pour avoir les mêmes résultats à chaque exécution
set_seed(42)

# ==========================================================
# Chemins des datasets
# ==========================================================

TRAIN_CSV = Path("data/dataset/train.csv")
TEST_CSV = Path("data/dataset/test.csv")

# modèle de base utilisé
MODEL_NAME = "camembert-base"

# dossier de sortie du modèle entraîné
OUT_DIR = Path("models/camembert_frnfr")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# dossier pour sauvegarder les résultats
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# paramètres du modèle
MAX_LENGTH = 256     # longueur maximale des phrases
EPOCHS = 5           # nombre de passes d'entraînement
BATCH_SIZE = 8       # nombre d'exemples traités en même temps
LR = 2e-5            # vitesse d’apprentissage

# classes du problème
LABELS = ["FR", "NFR"]

# dictionnaire pour convertir les labels en nombres
label2id = {lbl: i for i, lbl in enumerate(LABELS)}

# dictionnaire inverse pour reconvertir en texte
id2label = {i: lbl for lbl, i in label2id.items()}


# ==========================================================
# Fonction pour générer les graphiques
# ==========================================================

def plot_metrics_and_confusion(metrics_df, cm, accuracy, out_path):

    # création d'une figure avec deux graphiques
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # =============================
    # Graphique des métriques
    # =============================
    ax0 = axes[0]

    x = np.arange(len(LABELS))
    width = 0.25

    # récupération des métriques
    prec = metrics_df["precision"].values
    rec = metrics_df["recall"].values
    f1 = metrics_df["f1-score"].values

    # création des barres
    b1 = ax0.bar(x - width, prec, width, label="precision")
    b2 = ax0.bar(x, rec, width, label="recall")
    b3 = ax0.bar(x + width, f1, width, label="f1-score")

    # titre du graphique
    ax0.set_title(f"CamemBERT - Metrics (Acc={accuracy:.3f})")

    ax0.set_ylabel("Score")
    ax0.set_ylim(0, 1)

    ax0.set_xticks(x)
    ax0.set_xticklabels(LABELS)

    ax0.legend()

    # affichage des valeurs sur les barres
    for bars in [b1, b2, b3]:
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

    # =============================
    # Matrice de confusion
    # =============================
    ax1 = axes[1]

    # calcul du pourcentage par ligne
    cm_row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, cm_row_sum, where=cm_row_sum != 0)

    # affichage visuel
    im = ax1.imshow(cm_norm)

    ax1.set_title("Confusion Matrix (row %)")
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("Actual")

    ax1.set_xticks(range(len(LABELS)))
    ax1.set_yticks(range(len(LABELS)))

    ax1.set_xticklabels(LABELS)
    ax1.set_yticklabels(LABELS)

    # affichage des valeurs dans chaque case
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            txt = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"
            ax1.text(j, i, txt, ha="center", va="center")

    fig.colorbar(im, ax=ax1)

    plt.tight_layout()

    # sauvegarde de l'image
    plt.savefig(out_path, dpi=300, bbox_inches="tight")

    plt.show()


# ==========================================================
# Fonction pour calculer les métriques pendant training
# ==========================================================

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    # récupérer la classe avec la plus grande probabilité
    preds = np.argmax(logits, axis=1)

    # calcul de l'accuracy
    return {"accuracy": accuracy_score(labels, preds)}


# ==========================================================
# Fonction principale
# ==========================================================

def main():

    # lecture des datasets
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    # garder seulement FR et NFR
    train_df = train_df[train_df["label"].isin(LABELS)].copy()
    test_df = test_df[test_df["label"].isin(LABELS)].copy()

    # convertir les labels texte en nombres
    train_df["labels"] = train_df["label"].map(label2id)
    test_df["labels"] = test_df["label"].map(label2id)

    # conversion vers format HuggingFace Dataset
    train_ds = Dataset.from_pandas(train_df[["text", "labels"]])
    test_ds = Dataset.from_pandas(test_df[["text", "labels"]])

    # chargement du tokenizer CamemBERT
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # fonction de tokenisation
    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    # tokenisation des datasets
    train_ds = train_ds.map(tokenize_fn, batched=True)
    test_ds = test_ds.map(tokenize_fn, batched=True)

    # padding dynamique
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # chargement du modèle CamemBERT
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        label2id=label2id,
        id2label=id2label,
    )

    # paramètres d'entraînement
    training_args = TrainingArguments(
        output_dir=str(OUT_DIR / "runs"),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LR,
        weight_decay=0.01,
        fp16=False,
        report_to="none",
    )

    # création du Trainer HuggingFace
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("\n===== TRAINING CamemBERT =====")

    # entraînement du modèle
    trainer.train()

    print("\n===== EVALUATION on TEST =====")

    # prédiction sur le dataset test
    pred = trainer.predict(test_ds)

    logits = pred.predictions
    y_true = pred.label_ids
    y_pred = np.argmax(logits, axis=1)

    # calcul accuracy
    acc = accuracy_score(y_true, y_pred)

    print(f"Accuracy (CamemBERT) = {acc:.4f}\n")

    # reconvertir labels numériques en texte
    y_true_lbl = [id2label[i] for i in y_true]
    y_pred_lbl = [id2label[i] for i in y_pred]

    # rapport de classification
    print(classification_report(y_true_lbl, y_pred_lbl, labels=LABELS, zero_division=0))

    # conversion en dataframe
    report_dict = classification_report(
        y_true_lbl, y_pred_lbl, labels=LABELS, output_dict=True, zero_division=0
    )

    report_df = pd.DataFrame(report_dict).T
    metrics_df = report_df.loc[LABELS, ["precision", "recall", "f1-score"]].round(4)

    # matrice de confusion
    cm = confusion_matrix(y_true_lbl, y_pred_lbl, labels=LABELS)

    # sauvegarde du modèle
    trainer.save_model(str(OUT_DIR))
    tokenizer.save_pretrained(str(OUT_DIR))

    # sauvegarde mapping labels
    pd.Series(label2id).to_json(OUT_DIR / "label2id.json")

    # sauvegarde métriques
    with open(RESULTS_DIR / "camembert_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "model": "CamemBERT",
            "accuracy": float(acc),
            "FR_precision": float(metrics_df.loc["FR", "precision"]),
            "FR_recall": float(metrics_df.loc["FR", "recall"]),
            "FR_f1": float(metrics_df.loc["FR", "f1-score"]),
            "NFR_precision": float(metrics_df.loc["NFR", "precision"]),
            "NFR_recall": float(metrics_df.loc["NFR", "recall"]),
            "NFR_f1": float(metrics_df.loc["NFR", "f1-score"]),
            "macro_f1": float(report_df.loc["macro avg", "f1-score"]),
            "weighted_f1": float(report_df.loc["weighted avg", "f1-score"]),
        }, f, ensure_ascii=False, indent=2)

    # génération graphique
    plot_metrics_and_confusion(
        metrics_df,
        cm,
        acc,
        RESULTS_DIR / "camembert_results.png"
    )

    print("\n✅ Saved:")
    print(f" - {OUT_DIR}")
    print(" - results/camembert_metrics.json")
    print(" - results/camembert_results.png")


# lancement du script
if __name__ == "__main__":
    main()