# build_dataset_with_requirement_filter.py
# ------------------------------------------------------------
# Génère UN SEUL CSV global (id, source, text, label)
# à partir des .txt dans data/extracted/
# + filtre (optionnel) pour ne garder que les phrases qui ressemblent à des exigences.
#
# ✅ Sortie: data/dataset/all_labels.csv
# ------------------------------------------------------------

from pathlib import Path
import csv
import hashlib
import random
import re
from typing import List

# Tes modules (inchangés)
from src.preprocess.cleaner import clean_for_segmentation
from src.preprocess.segmenter import segment_sentences

EXTRACTED = Path("data/extracted")
OUT = Path("data/dataset")
OUT.mkdir(parents=True, exist_ok=True)

MIN_LEN = 30
MAX_PER_FILE = 3000         # garde la même logique: limite par fichier
SHUFFLE = True

# ✅ 1) Active / désactive le filtre d’exigences
FILTER_REQUIREMENTS_ONLY = True

# ✅ 2) Si True: si une phrase n’est pas une exigence → on la SKIP
#    Si False: on la garde mais on met label="OTHER"
SKIP_NON_REQUIREMENTS = True

# ✅ 3) Labels par défaut
DEFAULT_LABEL_FOR_REQUIREMENT = ""       # vide pour annotation manuelle
DEFAULT_LABEL_FOR_NON_REQUIREMENT = "OTHER"

# ------------------------------------------------------------
# Heuristiques robustes pour détecter exigences/besoins
# ------------------------------------------------------------

REQ_HINTS_STRONG: List[str] = [
    "doit", "devra", "devront", "sera", "seront",
    "il est demandé", "il est exigé", "il est obligatoire",
    "il est requis", "il est attendu",
    "est tenu de", "sera tenu de", "a l'obligation de",
    "conditionne", "sous peine de", "à défaut",

    "conformément à", "dans le respect de",
    "en application de", "en vertu de",
    "selon les dispositions",
    "doit respecter", "devra respecter",
    "mise en conformité", "certification",
    "norme", "référentiel", "rgpd", "rgaa",

    "délai", "dans un délai", "au plus tard",
    "date limite", "planning", "calendrier",
    "livré avant", "mise en production",

    "livrable", "rapport", "documentation",
    "maquette", "wireframe", "prototype",
    "cahier des charges", "spécifications",
    "bordereau", "bpu", "dpgf",

    "hébergement", "serveur", "cms", "drupal",
    "wordpress", "ssl", "https", "sécurité",
    "authentification", "api", "webservice",
    "interopérabilité", "base de données",
    "migration", "intégration", "performance",
    "responsive", "seo", "accessibilité",

    "fonctionnalité", "extranet", "espace membre",
    "module", "moteur de recherche",
    "navigation", "interface", "workflow",
    "gestion des utilisateurs",
    "création autonome", "publication",
    "mise en ligne", "prise en main",

    "maintenance", "support", "assistance",
    "accompagnement", "formation",
    "transfert de compétences",

    "objectif", "indicateur", "indicateurs",
    "note minimale", "éco-index",
    "temps de chargement", "taux de rebond",

    "budget", "enveloppe", "montant maximum",
    "forfaitaire", "ht", "ttc",

    "responsabilité", "propriété intellectuelle",
    "cession de droits", "confidentialité",
]

RE_OBLIGATION = re.compile(
    r"\b(devra|doit|devront|est tenu de|sera tenu de|a l'obligation de|il est (exigé|requis|demandé|obligatoire))\b",
    re.IGNORECASE
)

RE_SUBJECT_STRUCTURE = re.compile(
    r"\b(le site|la plateforme|l'extranet|la solution|le prestataire|le titulaire|le candidat)\s+(devra|doit|sera)\b",
    re.IGNORECASE
)

RE_JUST_ADDRESS = re.compile(r"\b(\d{1,4}\s+rue|\bavenue\b|\bboulevard\b|\bcp\b|\b\d{5}\b)\b", re.IGNORECASE)
RE_ARTICLE_HEADER = re.compile(r"^\s*article\s+\d+", re.IGNORECASE)


def looks_like_requirement(text: str) -> bool:
    t = text.strip()
    if len(t) < MIN_LEN:
        return False

    if RE_ARTICLE_HEADER.search(t):
        return False

    if RE_JUST_ADDRESS.search(t) and len(t) < 80:
        return False

    if RE_OBLIGATION.search(t) or RE_SUBJECT_STRUCTURE.search(t):
        return True

    low = t.lower()
    for kw in REQ_HINTS_STRONG:
        if kw in low:
            return True

    return False


def make_id(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def build_one_csv(txt_files: list[Path], out_path: Path):
    rows = []
    seen_global = set()  # ✅ dédoublonnage global (entre tous les fichiers)

    for txt_file in txt_files:
        raw = txt_file.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_for_segmentation(raw)
        sentences = segment_sentences(cleaned)

        seen_local = set()
        count_local = 0

        for s in sentences:
            s = s.strip()
            if len(s) < MIN_LEN:
                continue

            # dédoublonnage local + global
            if s in seen_local or s in seen_global:
                continue
            seen_local.add(s)
            seen_global.add(s)

            is_req = looks_like_requirement(s) if FILTER_REQUIREMENTS_ONLY else True

            if FILTER_REQUIREMENTS_ONLY and not is_req and SKIP_NON_REQUIREMENTS:
                continue

            label = DEFAULT_LABEL_FOR_REQUIREMENT if is_req else DEFAULT_LABEL_FOR_NON_REQUIREMENT

            rows.append({
                "id": make_id(s),
                "source": txt_file.name,
                "text": s,
                "label": label
            })

            count_local += 1
            if MAX_PER_FILE and count_local >= MAX_PER_FILE:
                break

    if SHUFFLE:
        random.shuffle(rows)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "source", "text", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ CSV global généré: {out_path} ({len(rows)} lignes)")


def main():
    txt_files = sorted(EXTRACTED.glob("*.txt"))
    if not txt_files:
        print("⚠️ Aucun fichier .txt trouvé dans data/extracted/")
        return

    out_path = OUT / "all_labels.csv"
    build_one_csv(txt_files, out_path)


if __name__ == "__main__":
    main()