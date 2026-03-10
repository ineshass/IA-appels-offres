# scripts/split_dataset.py

# bibliothèque pour lire et manipuler les fichiers CSV
import pandas as pd

# permet de gérer les chemins de fichiers de manière propre (compatible Windows/Linux)
from pathlib import Path

# fonction de sklearn pour diviser un dataset en train et test
from sklearn.model_selection import train_test_split


# chemin du dataset principal contenant les exigences FR/NFR
INPUT_CSV = Path("data/FNFC_FRNFR_FR_augmented.csv")

# dossier où seront sauvegardés les nouveaux fichiers train et test
OUT_DIR = Path("data/dataset")

# créer le dossier automatiquement s'il n'existe pas
OUT_DIR.mkdir(parents=True, exist_ok=True)

# chemin du fichier train qui sera généré
TRAIN_CSV = OUT_DIR / "train.csv"

# chemin du fichier test qui sera généré
TEST_CSV = OUT_DIR / "test.csv"

# seed aléatoire pour que le split soit reproductible pour que le split soit toujours le même
# si tu relances le code tu obtiens le même résultat
RANDOM_STATE = 42

# pourcentage du dataset réservé pour le test (20%)
TEST_SIZE = 0.2


def main():

    # lecture du fichier CSV contenant le dataset
    df = pd.read_csv(INPUT_CSV)

    # suppression des lignes où text ou label sont vides
    df = df.dropna(subset=["text", "label"]).copy()

    # nettoyage de la colonne text
    # conversion en string + suppression des espaces inutiles
    df["text"] = df["text"].astype(str).str.strip()

    # nettoyage de la colonne label
    # conversion en string + suppression espaces + majuscules
    df["label"] = df["label"].astype(str).str.strip().str.upper()

    # garder uniquement les classes utiles pour le projet
    # FR = Functional Requirement
    # NFR = Non Functional Requirement
    df = df[df["label"].isin(["FR", "NFR"])].copy()

    # afficher les informations du dataset
    print("Dataset total:", df.shape)

    # afficher combien de FR et NFR existent
    print(df["label"].value_counts())

    # division du dataset en train et test
    train_df, test_df = train_test_split(

        # dataset à diviser
        df,

        # 20% pour test
        test_size=TEST_SIZE,

        # pour garder la reproductibilité
        random_state=RANDOM_STATE,

        # stratify permet de garder le même destribution FR/NFR
        # dans train et test
        stratify=df["label"]
    )

    # sauvegarde du dataset train dans un CSV
    train_df.to_csv(TRAIN_CSV, index=False, encoding="utf-8")

    # sauvegarde du dataset test dans un CSV
    test_df.to_csv(TEST_CSV, index=False, encoding="utf-8")

    # afficher les résultats du split
    print("\n✅ Split terminé")

    # afficher taille train
    print("Train:", train_df.shape)

    # afficher distribution des labels dans train
    print(train_df["label"].value_counts())

    # afficher taille test
    print("\nTest:", test_df.shape)

    # afficher distribution des labels dans test
    print(test_df["label"].value_counts())

    # afficher les chemins des fichiers sauvegardés
    print(f"\nSaved:\n- {TRAIN_CSV}\n- {TEST_CSV}")


# exécute la fonction main si le script est lancé directement
if __name__ == "__main__":
    main()