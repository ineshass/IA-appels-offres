import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

INPUT_CSV = Path("data/dataset/all_labels.csv")
OUT_DIR = Path("data/dataset")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_CSV = OUT_DIR / "all_labels_clean.csv"
TRAIN_CSV = OUT_DIR / "train.csv"
TEST_CSV = OUT_DIR / "test.csv"

ALLOWED_LABELS = {"fonctionnel", "juridique", "technique"}

# =========================
# 1) LOAD
# =========================
df = pd.read_csv(INPUT_CSV)

print("✅ Fichier chargé :", INPUT_CSV)
print("Nombre de lignes (brut) :", len(df))

# =========================
# 2) DIAGNOSTIC (AVANT)
# =========================
print("\n--- DIAGNOSTIC AVANT NETTOYAGE ---")
print("Labels vides :", df["label"].isnull().sum())
print("Textes vides :", df["text"].isnull().sum())
print("Doublons (text) :", df.duplicated(subset=["text"]).sum())

print("\nDistribution des labels (brut) :")
print(df["label"].value_counts(dropna=False))

# =========================
# 3) CLEAN LABELS
# =========================
df["label"] = (
    df["label"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Garder seulement les 3 classes
before_filter = len(df)
df = df[df["label"].isin(ALLOWED_LABELS)].copy()
print(f"\nLignes supprimées (labels hors {ALLOWED_LABELS}) : {before_filter - len(df)}")

# =========================
# 4) CLEAN TEXT (minimal)
# =========================
# Supprimer lignes avec texte vide/après strip
df["text"] = df["text"].astype(str)
before_text = len(df)
df = df[df["text"].str.strip().ne("")].copy()
print("Lignes supprimées (texte vide) :", before_text - len(df))

# =========================
# 5) REMOVE DUPLICATES
# =========================
before_dup = len(df)
df = df.drop_duplicates(subset=["text"]).copy()
print("Lignes supprimées (doublons text) :", before_dup - len(df))

# =========================
# 6) DIAGNOSTIC (APRÈS)
# =========================
print("\n--- DIAGNOSTIC APRÈS NETTOYAGE ---")
print("Nombre de lignes (clean) :", len(df))
print("Distribution finale :")
print(df["label"].value_counts())

# =========================
# 7) SAVE CLEAN CSV
# =========================
df.to_csv(CLEAN_CSV, index=False, encoding="utf-8")
print("\n✅ CSV clean sauvegardé :", CLEAN_CSV)

# =========================
# 8) TRAIN/TEST SPLIT
# =========================
# stratify = garde le même pourcentage de chaque classe dans train et test
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

train_df.to_csv(TRAIN_CSV, index=False, encoding="utf-8")
test_df.to_csv(TEST_CSV, index=False, encoding="utf-8")

print("\n✅ Split terminé")
print("Train :", len(train_df), "->", TRAIN_CSV)
print("Test  :", len(test_df), "->", TEST_CSV)

print("\nDistribution Train :")
print(train_df["label"].value_counts())

print("\nDistribution Test :")
print(test_df["label"].value_counts())