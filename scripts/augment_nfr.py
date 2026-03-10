# ============================
# 1) IMPORT DES LIBRAIRIES
# ============================

# pandas : lire et manipuler les fichiers CSV
import pandas as pd

# MarianMTModel et MarianTokenizer : modèles de traduction de HuggingFace
from transformers import MarianMTModel, MarianTokenizer

# tqdm : afficher une barre de progression pendant le traitement
from tqdm import tqdm


# ============================
# 2) CHEMINS DES FICHIERS
# ============================

# Dataset d'entrée : dataset déjà traduit en français
INPUT_PATH = "data/FNFC_FRNFR_FR.csv"

# Dataset de sortie : dataset après augmentation des NFR
OUTPUT_PATH = "data/FNFC_FRNFR_FR_augmented.csv"


# ============================
# 3) CHARGEMENT DES MODÈLES DE TRADUCTION
# ============================

# modèle pour traduire français -> anglais
model_fr_en = "Helsinki-NLP/opus-mt-fr-en"

# modèle pour traduire anglais -> français
model_en_fr = "Helsinki-NLP/opus-mt-en-fr"


# charger le tokenizer et le modèle FR -> EN
tokenizer_fr_en = MarianTokenizer.from_pretrained(model_fr_en)
model_fr_en = MarianMTModel.from_pretrained(model_fr_en)

# charger le tokenizer et le modèle EN -> FR
tokenizer_en_fr = MarianTokenizer.from_pretrained(model_en_fr)
model_en_fr = MarianMTModel.from_pretrained(model_en_fr)


# ============================
# 4) FONCTION DE TRADUCTION
# ============================

def translate(texts, tokenizer, model):
    """
    Cette fonction traduit une liste de phrases.

    Paramètres :
    texts = liste de phrases
    tokenizer = tokenizer du modèle
    model = modèle de traduction

    Étapes :
    1. transformer le texte en tokens
    2. générer la traduction avec le modèle
    3. reconvertir les tokens en texte
    """

    # transformer les phrases en tokens compréhensibles par le modèle
    tokens = tokenizer(
        texts,
        return_tensors="pt",  # format PyTorch
        padding=True,         # ajoute du padding pour aligner les phrases
        truncation=True       # coupe les phrases trop longues
    )

    # génération de la traduction
    generated = model.generate(**tokens)

    # conversion des tokens traduits en texte lisible
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


# ============================
# 5) CHARGEMENT DU DATASET
# ============================

print("Chargement dataset...")

# lecture du dataset CSV
df = pd.read_csv(INPUT_PATH)


# ============================
# 6) SÉLECTION DES NFR
# ============================

# on sélectionne seulement les exigences Non Fonctionnelles
nfr = df[df["label"] == "NFR"].copy()

print("Nombre NFR original :", len(nfr))

# récupérer la liste des phrases NFR
texts = nfr["text"].tolist()


# ============================
# 7) AUGMENTATION PAR BACK-TRANSLATION
# ============================

# liste qui va contenir les nouvelles phrases générées
augmented = []

# boucle sur les phrases par petits lots (batchs de 8)
for i in tqdm(range(0, len(texts), 8)):

    batch = texts[i:i+8]

    # étape 1 : traduction français -> anglais
    en = translate(batch, tokenizer_fr_en, model_fr_en)

    # étape 2 : traduction anglais -> français
    fr = translate(en, tokenizer_en_fr, model_en_fr)

    # ajouter les nouvelles phrases générées
    augmented.extend(fr)


# ============================
# 8) CRÉATION DU DATASET AUGMENTÉ
# ============================

# créer un nouveau DataFrame avec les phrases générées
df_aug = pd.DataFrame({
    "text": augmented,
    "label": "NFR"  # toutes ces phrases restent des NFR
})


# ============================
# 9) CONCATÉNER AVEC LE DATASET ORIGINAL
# ============================

# fusionner dataset original + nouvelles phrases
df_final = pd.concat([df, df_aug], ignore_index=True)


# ============================
# 10) NETTOYAGE DU DATASET
# ============================

# supprimer les doublons
df_final = df_final.drop_duplicates()

# mélanger les lignes pour éviter un biais d'ordre
df_final = df_final.sample(frac=1).reset_index(drop=True)


# ============================
# 11) SAUVEGARDE DU DATASET FINAL
# ============================

# sauvegarder le dataset final augmenté
df_final.to_csv(OUTPUT_PATH, index=False)

print("Dataset final sauvegardé :", OUTPUT_PATH)

# afficher la nouvelle distribution FR/NFR
print(df_final["label"].value_counts())