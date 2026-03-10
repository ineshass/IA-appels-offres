# ============================
# 1) IMPORTS
# ============================

import os                  # Pour vérifier si un fichier existe (chemins, dossiers…)
import pandas as pd        # Pour lire/modifier/sauvegarder des fichiers CSV
from tqdm import tqdm      # Pour afficher une barre de progression pendant la traduction

# Bibliothèques HuggingFace pour charger un modèle de traduction EN -> FR
from transformers import MarianMTModel, MarianTokenizer


# ============================
# 2) PARAMÈTRES / CHEMINS
# ============================

# Fichier d'entrée : ton dataset original (multi-classes)
INPUT_PATH = "data/FNFC.csv"

# Fichier de sortie 1 : dataset converti en FR/NFR mais toujours en anglais
OUT_MAPPED_PATH = "data/FNFC_FRNFR_EN.csv"

# Fichier de sortie 2 : dataset converti en FR/NFR ET traduit en français
OUT_FR_PATH = "data/FNFC_FRNFR_FR.csv"

# Nom du modèle de traduction gratuit (anglais -> français)
MODEL_NAME = "Helsinki-NLP/opus-mt-en-fr"


# ============================
# 3) DÉTECTER LES COLONNES TEXTE/LABEL DANS LE CSV
# ============================

def detect_columns(df: pd.DataFrame):
    """
    Objectif :
    - Certains CSV ont des colonnes nommées 'text', 'label'
    - D'autres ont des noms différents ('requirement', 'class', etc.)
    Cette fonction essaye de deviner automatiquement quelle colonne contient :
    - le texte (l'exigence)
    - le label (la classe)
    """

    # Les noms possibles pour la colonne "texte"
    possible_text = ["text", "requirement", "sentence", "req"]

    # Les noms possibles pour la colonne "label"
    possible_label = ["label", "class", "category", "type"]

    # Cherche la première colonne qui correspond aux noms possibles
    text_col = next((c for c in possible_text if c in df.columns), None)
    label_col = next((c for c in possible_label if c in df.columns), None)

    # Si aucune colonne ne s'appelle comme ça, on utilise une règle de secours :
    # - 1ère colonne = texte
    # - dernière colonne = label
    if text_col is None:
        text_col = df.columns[0]
    if label_col is None:
        label_col = df.columns[-1]

    return text_col, label_col


# ============================
# 4) CHARGER FNFC.CSV
# ============================

def load_fnfc(path: str) -> pd.DataFrame:
    """
    Lit le fichier CSV.
    On suppose ici qu'il y a un header.
    (Si ton CSV n'a pas de header, il faudra adapter read_csv avec header=None)
    """
    df = pd.read_csv(path)
    return df


# ============================
# 5) CONVERTIR MULTI-CLASSES -> FR/NFR
# ============================

def map_to_frnfr(df: pd.DataFrame, text_col: str, label_col: str) -> pd.DataFrame:
    """
    Objectif :
    - Supprimer AU (ambiguous)
    - Convertir le reste en 2 classes :
        F -> FR
        tout le reste -> NFR
    - Nettoyer le texte (espaces)
    - Retourner un DataFrame avec seulement ["text", "label"]
    """

    df = df.copy()

    # Nettoyage : on s'assure que la colonne label est bien en string, sans espaces
    df[label_col] = df[label_col].astype(str).str.strip()

    # Supprimer la classe "AU" (ambiguë) car elle va gêner un modèle binaire FR/NFR
    df = df[df[label_col] != "AU"].copy()

    # Mapping :
    # - si label == "F" => FR (Functional Requirement)
    # - sinon => NFR (Non-Functional Requirement)
    df["label"] = df[label_col].apply(lambda x: "FR" if x == "F" else "NFR")

    # Nettoyage du texte : enlever espaces au début/fin
    df["text"] = df[text_col].astype(str).str.strip()

    # Enlever les textes vides (si jamais)
    df = df[df["text"].str.len() > 0].copy()

    # On garde uniquement les colonnes utiles
    return df[["text", "label"]]


# ============================
# 6) TRADUCTION EN BATCH (PLUS RAPIDE)
# ============================

def translate_batch(texts, tokenizer, model, batch_size=16, max_length=256):
    """
    Traduit une liste de phrases 'texts' en plusieurs mini-batchs.
    Pourquoi ?
    - Traduire 1 phrase à la fois est lent
    - En batch, c'est beaucoup plus rapide

    batch_size :
    - 16 est correct
    - si ton PC est lent ou RAM faible, mets 8 ou 4
    """

    outputs = []

    # On boucle sur la liste par paquets (batchs)
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]

        # Tokenisation : transformer le texte en tokens compréhensibles par le modèle
        enc = tokenizer(
            batch,
            return_tensors="pt",     # sortie PyTorch
            padding=True,            # ajoute du padding pour que toutes les phrases aient même longueur
            truncation=True,         # coupe si trop long
            max_length=max_length    # limite taille pour éviter trop de mémoire
        )

        # Génération : le modèle produit la traduction
        gen = model.generate(**enc, max_length=max_length)

        # Décodage : tokens -> texte
        out = tokenizer.batch_decode(gen, skip_special_tokens=True)

        outputs.extend(out)

    return outputs


# ============================
# 7) MAIN : PIPELINE COMPLET
# ============================

def main():
    # Vérifier que le fichier existe
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Fichier introuvable: {INPUT_PATH}")

    print("1) Chargement du CSV...")
    df_raw = load_fnfc(INPUT_PATH)

    # Détecter automatiquement les colonnes texte et label
    text_col, label_col = detect_columns(df_raw)
    print(f"Colonnes détectées -> text: '{text_col}', label: '{label_col}'")

    print("2) Conversion multi-classes -> FR/NFR (et suppression AU)...")
    df_mapped = map_to_frnfr(df_raw, text_col, label_col)

    # Sauvegarder le dataset FR/NFR (anglais)
    df_mapped.to_csv(OUT_MAPPED_PATH, index=False, encoding="utf-8")
    print("Sauvé:", OUT_MAPPED_PATH)

    # Afficher le nombre FR/NFR pour vérifier que tout est OK
    print(df_mapped["label"].value_counts())

    print("3) Traduction EN -> FR (Helsinki-NLP, gratuit)...")

    # Charger tokenizer + modèle de traduction
    tokenizer = MarianTokenizer.from_pretrained(MODEL_NAME)
    model = MarianMTModel.from_pretrained(MODEL_NAME)

    # Liste des phrases à traduire
    texts = df_mapped["text"].tolist()

    # Traduction en batch, avec barre de progression
    translated = []
    batch_size = 16  # si PC lent: mets 8 ou 4

    # tqdm affiche la progression (0% -> 100%)
    for i in tqdm(range(0, len(texts), batch_size), desc="Translating"):
        batch = texts[i:i+batch_size]

        # Ici batch_size=len(batch) parce qu'on traduit exactement ce petit batch
        translated.extend(translate_batch(batch, tokenizer, model, batch_size=len(batch)))

    # Copier le dataset FR/NFR et remplacer le texte anglais par texte français
    df_fr = df_mapped.copy()
    df_fr["text"] = translated

    # Optionnel : supprimer doublons (même texte, même label)
    df_fr = df_fr.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)

    # Sauvegarder le dataset final français
    df_fr.to_csv(OUT_FR_PATH, index=False, encoding="utf-8")
    print("Sauvé:", OUT_FR_PATH)

    # Statistiques finales
    print("Taille finale:", df_fr.shape)
    print(df_fr["label"].value_counts())


# ============================
# 8) LANCEMENT
# ============================

if __name__ == "__main__":
    main()