import json
import re
import statistics
from pathlib import Path

MIN_TOKENS = 220
TARGET_MAX_TOKENS = 650
HARD_MAX_TOKENS = 780
OVERLAP_WORDS = 45


def estimate_tokens(text: str) -> int:
    """Estime le nombre de tokens pour du texte français (~1.35 token par mot)."""
    if not text:
        return 0
    return int(len(text.split()) * 1.35)


def detect_section(text: str, current_section: str) -> str:
    """Repère le dernier titre structurel (Titre, Chapitre, Domaine) dans le texte."""
    patterns = [
        r"(?im)^(TITRE\s+[IVX0-9]+\s*[:\-–].*)$",
        r"(?im)^(CHAPITRE\s+[IVX0-9]+\s*[:\-–].*)$",
        r"(?im)^(DOMAINE\s*:.*)$",
        r"(?im)^(LES CONDITIONS D['’]ACC[ÈE]S.*)$",
        r"(?im)^(MISSIONS DE L['’]UNIVERSITE.*)$",
    ]
    found = current_section
    for line in text.splitlines():
        clean_line = line.strip()
        for pat in patterns:
            if re.match(pat, clean_line):
                found = clean_line[:120]
    return found


def split_markdown_table(table_text: str) -> list[str]:
    """Découpe un grand tableau Markdown en répétant son en-tête sur chaque segment."""
    lines = [ln for ln in table_text.splitlines() if ln.strip()]
    if len(lines) <= 3 or estimate_tokens(table_text) <= HARD_MAX_TOKENS:
        return [table_text.strip()]

    header = "\n".join(lines[:2])
    rows = lines[2:]

    sub_tables = []
    current_rows = []
    for row in rows:
        candidate = header + "\n" + "\n".join(current_rows + [row])
        if current_rows and estimate_tokens(candidate) > TARGET_MAX_TOKENS:
            sub_tables.append(header + "\n" + "\n".join(current_rows))
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        sub_tables.append(header + "\n" + "\n".join(current_rows))

    return sub_tables


def split_long_prose(text: str) -> list[str]:
    """Découpe un bloc de prose trop long avec chevauchement (overlap)."""
    words = text.split()
    if estimate_tokens(text) <= HARD_MAX_TOKENS:
        return [text.strip()]

    max_words = int(TARGET_MAX_TOKENS / 1.35)
    step = max(1, max_words - OVERLAP_WORDS)
    segments = []

    for start in range(0, len(words), step):
        slice_words = words[start : start + max_words]
        segments.append(" ".join(slice_words))
        if start + max_words >= len(words):
            break

    return segments


def segment_page_into_units(page_text: str) -> list[str]:
    """Sépare une page en unités logiques (articles juridiques, paragraphes ou tableaux)."""
    # Isoler d'abord les blocs de tableaux Markdown des blocs de texte normal
    raw_blocks = re.split(r"\n{2,}", page_text.strip())
    units = []

    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue
        if block.startswith("|") and "\n|---" in block:
            units.extend(split_markdown_table(block))
        else:
            # Découper aux frontières d'articles s'il y en a dans le bloc
            sub_articles = re.split(r"(?=\n?Article\s+\d+\s*[:\-–]?)", block)
            for art in sub_articles:
                art = art.strip()
                if art:
                    units.extend(split_long_prose(art))

    return units


def chunk_document(doc_record: dict) -> list[dict]:
    """Découpe un document entier en chunks calibrés entre 200 et 800 tokens."""
    doc_id = doc_record["doc_id"]
    chunks = []
    current_section = "Présentation générale"

    buffer_units = []
    buffer_page = 1
    buffer_section = current_section
    page_chunk_counters = {}

    def flush_buffer():
        nonlocal buffer_units
        if not buffer_units:
            return
        full_text = "\n\n".join(buffer_units).strip()
        page_chunk_counters[buffer_page] = page_chunk_counters.get(buffer_page, 0) + 1
        c_idx = page_chunk_counters[buffer_page]

        chunks.append(
            {
                "chunk_id": f"{doc_id}_p{buffer_page:02d}_c{c_idx:02d}",
                "doc_id": doc_id,
                "titre": doc_record["titre"],
                "emetteur": doc_record["emetteur"],
                "date_effet": doc_record["date_effet"],
                "origine_url": doc_record["origine_url"],
                "statut_diffusion": doc_record["statut_diffusion"],
                "page": buffer_page,
                "section": buffer_section,
                "nb_tokens_est": estimate_tokens(full_text),
                "text": full_text,
            }
        )
        buffer_units = []

    for page_obj in doc_record["pages"]:
        page_num = page_obj["page"]
        page_text = page_obj["text"]
        if not page_text.strip():
            continue

        current_section = detect_section(page_text, current_section)
        units = segment_page_into_units(page_text)

        for unit in units:
            if not buffer_units:
                buffer_page = page_num
                buffer_section = current_section

            candidate_text = "\n\n".join(buffer_units + [unit])
            candidate_tokens = estimate_tokens(candidate_text)

            if buffer_units and candidate_tokens > TARGET_MAX_TOKENS:
                flush_buffer()
                buffer_page = page_num
                buffer_section = current_section

            buffer_units.append(unit)

            # Si le tampon atteint déjà une taille suffisante et qu'on change d'unité majeure
            if estimate_tokens("\n\n".join(buffer_units)) >= MIN_TOKENS and unit.startswith("|"):
                flush_buffer()

    flush_buffer()
    return chunks


def run_chunking(
    input_path: Path = Path("data/processed/extracted_docs.jsonl"),
    output_path: Path = Path("data/processed/chunks.jsonl"),
) -> None:
    """Lit extracted_docs.jsonl, génère chunks.jsonl et affiche les statistiques."""
    if not input_path.exists():
        raise FileNotFoundError(f"Fichier d'ingestion introuvable : {input_path}")

    all_chunks = []
    with input_path.open("r", encoding="utf-8") as infile:
        for line in infile:
            doc_record = json.loads(line)
            doc_chunks = chunk_document(doc_record)
            all_chunks.extend(doc_chunks)
            print(f"[OK] {doc_record['doc_id']} -> {len(doc_chunks)} chunks générés")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as outfile:
        for ch in all_chunks:
            outfile.write(json.dumps(ch, ensure_ascii=False) + "\n")

    sizes = [c["nb_tokens_est"] for c in all_chunks]
    in_bounds = sum(1 for s in sizes if 200 <= s <= 800)
    print(f"\nTotal chunks sauvegardés dans {output_path} : {len(all_chunks)}")
    print(
        f"Distribution tokens estimés -> min={min(sizes)}, "
        f"médiane={int(statistics.median(sizes))}, max={max(sizes)}"
    )
    print(f"Conformité [200, 800] tokens : {in_bounds}/{len(all_chunks)} chunks")


if __name__ == "__main__":
    run_chunking()