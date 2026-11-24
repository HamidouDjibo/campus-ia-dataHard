import json
import re
import unicodedata
from pathlib import Path
import pandas as pd
import pymupdf
from rapidocr_onnxruntime import RapidOCR

_OCR_ENGINE = None


def get_ocr_engine() -> RapidOCR:
    """Initialise le moteur RapidOCR une seule fois en mémoire."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def clean_text(text: str) -> str:
    """Nettoie le texte brut d'une page PDF tout en préservant sa structure."""
    if not text:
        return ""

    # 1. Normalisation Unicode et uniformisation des retours à la ligne
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\xa0", " ")

    # 2. Recollage des mots coupés par un tiret en fin de ligne
    text = re.sub(r"([A-Za-zÀ-ÖØ-öø-ÿ])-\s*\n\s*([A-Za-zÀ-ÖØ-öø-ÿ])", r"\1\2", text)

    # 3. Suppression des numéros de page isolés sur une ligne
    text = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", text)

    # 4. Compression des espaces multiples et des sauts de ligne excessifs
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def ocr_pdf_page(page: pymupdf.Page, dpi: int = 200) -> str:
    """Convertit une page scannée en image et extrait son texte par OCR."""
    engine = get_ocr_engine()
    pix = page.get_pixmap(dpi=dpi)
    img_bytes = pix.tobytes("png")

    result, _ = engine(img_bytes)
    if not result:
        return ""

    # result contient une liste de [coordonnees, texte, score_confiance]
    lines = [item[1] for item in result if item[1].strip()]
    return clean_text("\n".join(lines))


def extract_page_content(page: pymupdf.Page) -> dict:
    """Extrait le texte et les tableaux d'une page PDF, avec bascule OCR si scannée."""
    tabs = page.find_tables()
    tables_list = tabs.tables if tabs else []
    used_ocr = False

    if not tables_list:
        cleaned = clean_text(page.get_text("text"))
    else:
        table_rects = [pymupdf.Rect(t.bbox) for t in tables_list]
        non_table_blocks = []

        for block in page.get_text("blocks"):
            if block[6] != 0:
                continue
            center = pymupdf.Point((block[0] + block[2]) / 2, (block[1] + block[3]) / 2)
            if not any(rect.contains(center) for rect in table_rects):
                non_table_blocks.append(block[4].strip())

        outside_text = clean_text("\n\n".join(non_table_blocks))
        markdown_tables = [
            t.to_markdown().replace("<br>", " ").strip() for t in tables_list
        ]

        parts = [p for p in [outside_text, *markdown_tables] if p]
        cleaned = "\n\n".join(parts)

    # Bascule automatique vers l'OCR si la couche texte native est absente ou quasi vide
    if len(cleaned) < 50:
        cleaned = ocr_pdf_page(page)
        used_ocr = True

    return {
        "page": page.number + 1,
        "text": cleaned,
        "used_ocr": used_ocr,
        "needs_ocr": len(cleaned) < 50,
    }


def extract_pdf_document(pdf_path: Path) -> list[dict]:
    """Extrait l'ensemble des pages d'un fichier PDF."""
    pages_data = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            pages_data.append(extract_page_content(page))
    return pages_data


def run_ingestion(
    sources_csv: Path = Path("data/sources.csv"),
    raw_dir: Path = Path("data/raw"),
    output_path: Path = Path("data/processed/extracted_docs.jsonl"),
) -> None:
    """Orchestre l'extraction de tous les documents référencés dans sources.csv."""
    if not sources_csv.exists():
        raise FileNotFoundError(f"Registre introuvable : {sources_csv}")

    df = pd.read_csv(sources_csv, dtype=str).fillna("")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    processed_count = 0
    with output_path.open("w", encoding="utf-8") as out_file:
        for _, row in df.iterrows():
            doc_id = row["doc_id"].strip()
            filename = row["fichier"].strip()
            pdf_path = raw_dir / filename

            if not pdf_path.exists():
                print(f"[ALERTE] Fichier manquant pour {doc_id} : {pdf_path}")
                continue

            pages = extract_pdf_document(pdf_path)
            ocr_used_count = sum(1 for p in pages if p["used_ocr"])
            failed_count = sum(1 for p in pages if p["needs_ocr"])

            record = {
                "doc_id": doc_id,
                "titre": row["titre"].strip(),
                "emetteur": row["emetteur"].strip(),
                "date_effet": row["date_effet"].strip(),
                "origine_url": row["origine_url"].strip(),
                "statut_diffusion": row["statut_diffusion"].strip(),
                "nb_pages": len(pages),
                "pages": pages,
            }

            out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            processed_count += 1
            print(
                f"[OK] {doc_id} ({filename}) -> {len(pages)} pages "
                f"(OCR utilisé sur {ocr_used_count} pages, échecs={failed_count})"
            )

    print(f"\nIngestion terminée : {processed_count} document(s) sauvegardé(s) dans {output_path}")


if __name__ == "__main__":
    run_ingestion()