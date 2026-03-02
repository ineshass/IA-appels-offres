from pathlib import Path

from src.extract.pdf_extractor import extract_pdf_smart
from src.extract.docx_extractor import extract_docx_smart
from src.extract.ocr_extractor import ocr_bytes

RAW = Path("data/raw")
OUT = Path("data/extracted")
OUT.mkdir(parents=True, exist_ok=True)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

def save_txt(stem: str, text: str):
    (OUT / f"{stem}.txt").write_text(text, encoding="utf-8")

def main():
    files = list(RAW.glob("*"))
    if not files:
        print("❌ Aucun fichier dans data/raw")
        return

    for f in files:
        ext = f.suffix.lower()

        try:
            if ext == ".pdf":
                print(f"[PDF] -> {f.name}")
                text = extract_pdf_smart(f, min_text_chars=80, dpi_ocr=220, include_tables=True)
                save_txt(f.stem, text)

            elif ext == ".docx":
                print(f"[DOCX] -> {f.name}")
                text = extract_docx_smart(f, ocr_only_big_images=True)
                save_txt(f.stem, text)

            elif ext in IMG_EXTS:
                print(f"[IMAGE OCR] -> {f.name}")
                img_bytes = f.read_bytes()
                text = ocr_bytes(img_bytes)
                save_txt(f.stem, text)

            else:
                print(f"[SKIP] {f.name} (format non supporté)")

        except Exception as e:
            print(f"❌ Erreur avec {f.name}: {e}")

    print("\n✅ Extraction terminée → data/extracted")

if __name__ == "__main__":
    main()