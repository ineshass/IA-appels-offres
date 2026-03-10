from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed,
)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =========================
# CONFIG
# =========================
set_seed(42)

TRAIN_CSV = Path("data/dataset/train.csv")
TEST_CSV = Path("data/dataset/test.csv")

MODEL_NAME = "camembert-base"
OUT_DIR = Path("models/camembert_ao_fr")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_LENGTH = 256
EPOCHS = 5          # si lent -> 3
BATCH_SIZE = 8      # si lent -> 4
LR = 2e-5

LABELS = ["fonctionnel", "juridique", "technique"]
label2id = {lbl: i for i, lbl in enumerate(LABELS)}
id2label = {i: lbl for lbl, i in label2id.items()}

# =========================
# LOAD DATA
# =========================
train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)

train_df = train_df[train_df["label"].isin(LABELS)].copy()
test_df = test_df[test_df["label"].isin(LABELS)].copy()

train_df["labels"] = train_df["label"].map(label2id)
test_df["labels"] = test_df["label"].map(label2id)

train_ds = Dataset.from_pandas(train_df[["text", "labels"]])
test_ds = Dataset.from_pandas(test_df[["text", "labels"]])

# =========================
# TOKENIZER + TOKENIZATION
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

train_ds = train_ds.map(tokenize_fn, batched=True)
test_ds = test_ds.map(tokenize_fn, batched=True)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# =========================
# MODEL
# =========================
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    label2id=label2id,
    id2label=id2label,
)

# =========================
# METRICS
# =========================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}

# =========================
# TRAINING ARGS (transformers 5.2.0)
# =========================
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

# ⚠️ transformers 5.2.0: PAS de tokenizer=... dans Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# =========================
# TRAIN
# =========================
print("\n===== TRAINING CamemBERT (CPU) =====")
trainer.train()

# =========================
# EVAL
# =========================
print("\n===== EVALUATION on TEST =====")
pred = trainer.predict(test_ds)
logits = pred.predictions
y_true = pred.label_ids
y_pred = np.argmax(logits, axis=1)

acc = accuracy_score(y_true, y_pred)
print(f"Accuracy (CamemBERT) = {acc:.4f}\n")

y_true_lbl = [id2label[i] for i in y_true]
y_pred_lbl = [id2label[i] for i in y_pred]

print("Classification report:\n")
print(classification_report(y_true_lbl, y_pred_lbl, labels=LABELS))

# =========================
# PLOTS
# =========================
report_dict = classification_report(
    y_true_lbl, y_pred_lbl, labels=LABELS, output_dict=True, zero_division=0
)
report_df = pd.DataFrame(report_dict).T
metrics_df = report_df.loc[LABELS, ["precision", "recall", "f1-score"]].round(3)

cm = confusion_matrix(y_true_lbl, y_pred_lbl, labels=LABELS)

cm_row_sum = cm.sum(axis=1, keepdims=True)
cm_norm = np.divide(cm, cm_row_sum, where=cm_row_sum != 0)

annot = np.empty_like(cm).astype(object)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Bar chart metrics with exact values
ax0 = axes[0]
x = np.arange(len(LABELS))
width = 0.25

prec = metrics_df["precision"].values
rec = metrics_df["recall"].values
f1 = metrics_df["f1-score"].values

b1 = ax0.bar(x - width, prec, width, label="precision")
b2 = ax0.bar(x, rec, width, label="recall")
b3 = ax0.bar(x + width, f1, width, label="f1-score")

ax0.set_title(f"CamemBERT: Precision/Recall/F1 (Acc={acc:.3f})")
ax0.set_ylabel("Score")
ax0.set_ylim(0, 1)
ax0.set_xticks(x)
ax0.set_xticklabels(LABELS)
ax0.legend()

def add_labels(bars):
    for bar in bars:
        h = bar.get_height()
        ax0.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.3f}",
                 ha="center", va="bottom", fontsize=9)

add_labels(b1); add_labels(b2); add_labels(b3)

# Confusion matrix
ax1 = axes[1]
sns.heatmap(
    cm_norm, annot=annot, fmt="",
    cmap="Blues",
    xticklabels=LABELS, yticklabels=LABELS,
    cbar=True, ax=ax1
)
ax1.set_title("Confusion Matrix (count + row %)")
ax1.set_xlabel("Predicted")
ax1.set_ylabel("Actual")

plt.tight_layout()
plt.savefig(OUT_DIR / "camembert_results.png", dpi=300, bbox_inches="tight")
plt.show()

# =========================
# SAVE MODEL + TOKENIZER
# =========================
print("\n===== SAVING MODEL =====")
trainer.save_model(str(OUT_DIR))
tokenizer.save_pretrained(str(OUT_DIR))
(pd.Series(label2id)).to_json(OUT_DIR / "label2id.json")

print(f"✅ Saved to: {OUT_DIR}")
print(f"✅ Figure saved: {OUT_DIR / 'camembert_results.png'}")