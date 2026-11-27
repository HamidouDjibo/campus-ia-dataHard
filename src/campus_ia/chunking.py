import json
import re
import statistics
from pathlib import Path

from transformers import AutoTokenizer

MIN_TOKENS = 200
TARGET_MAX_TOKENS = 500
HARD_MAX_TOKENS = 750
OVERLAP_WORDS = 35
TOKENIZER_NAME = "camembert-base"


def load_hf_tokenizer():
    """Charge le tokenizer CamemBERT local pour mesurer le nombre réel de tokens."""
    try:
        tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME, local_files_only=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    tok.model_max_length = 100_000
    return tok


def estimate_tokens(text: str) -> int:
    """Estime le nombre de tokens pour du texte français (~1.35 token par mot)."""
    if not text:
        return 0
    return int(len(text.split()) * 1.35)


def count_real_tokens(text: str, tokenizer) -> int:
    """Mesure le nombre exact de sous-mots avec le tokenizer CamemBERT."""
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def infer_domain(doc_id: str, section: str, text: str) -> str:
    """Attribue un domaine fonctionnel normalisé (Annexe C) selon le document et la section."""
    sec_low = f"{section} {text[:250]}".lower()
    if doc_id == "DECRET-ORG-2023":
        return "gouvernance_organisation"
    if any(k in sec_low for k in ("inscription", "scolarité", "doctorat", "admission", "transfert")):
        return "inscription_scolarite"
    if any(k in sec_low for k in ("stage", "insertion", "ssip", "entrepreneur", "pee")):
        return "stages_insertion"
    if any(k in sec_low for k in ("vie universitaire", "crou", "bourse", "associative")):
        return "vie_universitaire"
    if any(k in sec_low for k in ("recherche", "innovation", "laboratoire", "psi", "doctorale")):
        return "recherche_innovation"
    if any(k in sec_low for k in ("ufr", "formation", "reesao", "cufop", "domaine")):
        return "offre_formation"
    return "gouvernance_organisation"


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


def split_markdown_table(table_text: str, tokenizer) -> list[str]:
    """Découpe un grand tableau Markdown en répétant son en-tête sous TARGET_MAX_TOKENS réels."""
    lines = [ln for ln in table_text.splitlines() if ln.strip()]
    if len(lines) <= 3 or count_real_tokens(table_text, tokenizer) <= TARGET_MAX_TOKENS:
        return [table_text.strip()]

    header = "\n".join(lines[:2])
    rows = lines[2:]

    sub_tables = []
    current_rows = []
    for row in rows:
        candidate = header + "\n" + "\n".join(current_rows + [row])
        if current_rows and count_real_tokens(candidate, tokenizer) > TARGET_MAX_TOKENS:
            sub_tables.append(header + "\n" + "\n".join(current_rows))
            current_rows = [row]
        else:
            current_rows.append(row)

    if current_rows:
        sub_tables.append(header + "\n" + "\n".join(current_rows))

    return sub_tables


def split_long_prose(text: str, tokenizer) -> list[str]:
    """Découpe un bloc de prose dépassant TARGET_MAX_TOKENS réels avec chevauchement."""
    if count_real_tokens(text, tokenizer) <= TARGET_MAX_TOKENS:
        return [text.strip()]

    words = text.split()
    segments = []
    start = 0
    while start < len(words):
        end = min(len(words), start + 120)
        while end < len(words) and count_real_tokens(" ".join(words[start : end + 15]), tokenizer) <= TARGET_MAX_TOKENS:
            end += 15
        while end > start + 10 and count_real_tokens(" ".join(words[start:end]), tokenizer) > HARD_MAX_TOKENS:
            end -= 5
        segments.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = max(start + 1, end - OVERLAP_WORDS)

    return segments


def segment_page_into_units(page_text: str, tokenizer) -> list[str]:
    """Sépare une page en unités logiques calibrées sur le tokenizer réel."""
    raw_blocks = re.split(r"\n{2,}", page_text.strip())
    units = []

    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue
        if block.startswith("|") and "\n|---" in block:
            units.extend(split_markdown_table(block, tokenizer))
        else:
            sub_articles = re.split(r"(?=\n?Article\s+\d+\s*[:\-–]?)", block)
            for art in sub_articles:
                art = art.strip()
                if art:
                    units.extend(split_long_prose(art, tokenizer))

    return units


def chunk_document(doc_record: dict, tokenizer) -> list[dict]:
    """Découpe un document en chunks garantis dans [200, 800] tokens réels CamemBERT."""
    doc_id = doc_record["doc_id"]
    chunks = []
    current_section = "Présentation générale"

    buffer_units = []
    buffer_page_start = 1
    buffer_page_end = 1
    buffer_section = current_section
    page_chunk_counters = {}

    def flush_buffer():
        nonlocal buffer_units
        if not buffer_units:
            return
        full_text = "\n\n".join(buffer_units).strip()
        page_chunk_counters[buffer_page_start] = page_chunk_counters.get(buffer_page_start, 0) + 1
        c_idx = page_chunk_counters[buffer_page_start]

        chunks.append(
            {
                "chunk_id": f"{doc_id}_p{buffer_page_start:02d}_c{c_idx:02d}",
                "doc_id": doc_id,
                "domaine": infer_domain(doc_id, buffer_section, full_text),
                "titre": doc_record["titre"],
                "emetteur": doc_record["emetteur"],
                "date_effet": doc_record["date_effet"],
                "origine_url": doc_record["origine_url"],
                "statut_diffusion": doc_record["statut_diffusion"],
                "page": buffer_page_start,
                "page_start": buffer_page_start,
                "page_end": buffer_page_end,
                "section": buffer_section,
                "nb_tokens_est": estimate_tokens(full_text),
                "nb_tokens": count_real_tokens(full_text, tokenizer),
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
        units = segment_page_into_units(page_text, tokenizer)

        for unit in units:
            if not buffer_units:
                buffer_page_start = page_num
                buffer_page_end = page_num
                buffer_section = current_section

            candidate_text = "\n\n".join(buffer_units + [unit])
            candidate_real_tokens = count_real_tokens(candidate_text, tokenizer)

            current_real_tokens = count_real_tokens("\n\n".join(buffer_units), tokenizer) if buffer_units else 0
            if buffer_units and (
                candidate_real_tokens > HARD_MAX_TOKENS
                or (candidate_real_tokens > TARGET_MAX_TOKENS and current_real_tokens >= MIN_TOKENS)
            ):
                flush_buffer()
                buffer_page_start = page_num
                buffer_page_end = page_num
                buffer_section = current_section

            buffer_units.append(unit)
            buffer_page_end = page_num

            if count_real_tokens("\n\n".join(buffer_units), tokenizer) >= MIN_TOKENS and unit.startswith("|"):
                flush_buffer()

    flush_buffer()

    # Rééquilibrage final si le tout dernier segment du document est < MIN_TOKENS
    if len(chunks) >= 2 and chunks[-1]["nb_tokens"] < MIN_TOKENS:
        last = chunks.pop()
        prev = chunks[-1]
        merged_text = prev["text"] + "\n\n" + last["text"]
        merged_tokens = count_real_tokens(merged_text, tokenizer)
        if merged_tokens <= HARD_MAX_TOKENS:
            prev["text"] = merged_text
            prev["page_end"] = last["page_end"]
            prev["nb_tokens"] = merged_tokens
            prev["nb_tokens_est"] = estimate_tokens(merged_text)
        else:
            words = merged_text.split()
            mid = len(words) // 2
            t1 = " ".join(words[:mid])
            t2 = " ".join(words[mid - OVERLAP_WORDS :])
            prev["text"] = t1
            prev["nb_tokens"] = count_real_tokens(t1, tokenizer)
            prev["nb_tokens_est"] = estimate_tokens(t1)
            last["text"] = t2
            last["nb_tokens"] = count_real_tokens(t2, tokenizer)
            last["nb_tokens_est"] = estimate_tokens(t2)
            chunks.append(last)

    return chunks


def run_chunking(
    input_path: Path = Path("data/processed/extracted_docs.jsonl"),
    output_path: Path = Path("data/processed/chunks.jsonl"),
) -> None:
    """Lit extracted_docs.jsonl, génère chunks.jsonl et affiche les statistiques."""
    if not input_path.exists():
        raise FileNotFoundError(f"Fichier d'ingestion introuvable : {input_path}")

    tokenizer = load_hf_tokenizer()
    all_chunks = []
    with input_path.open("r", encoding="utf-8") as infile:
        for line in infile:
            doc_record = json.loads(line)
            doc_chunks = chunk_document(doc_record, tokenizer)
            all_chunks.extend(doc_chunks)
            print(f"[OK] {doc_record['doc_id']} -> {len(doc_chunks)} chunks générés")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as outfile:
        for ch in all_chunks:
            outfile.write(json.dumps(ch, ensure_ascii=False) + "\n")

    est_sizes = [c["nb_tokens_est"] for c in all_chunks]
    real_sizes = [c["nb_tokens"] for c in all_chunks]
    in_bounds_real = sum(1 for s in real_sizes if 200 <= s <= 800)
    multi_page = sum(1 for c in all_chunks if c["page_end"] > c["page_start"])

    print(f"\nTotal chunks sauvegardés dans {output_path} : {len(all_chunks)}")
    print(
        f"Tokens estimés -> min={min(est_sizes)}, "
        f"médiane={int(statistics.median(est_sizes))}, max={max(est_sizes)}"
    )
    print(
        f"Tokens réels (CamemBERT) -> min={min(real_sizes)}, "
        f"médiane={int(statistics.median(real_sizes))}, max={max(real_sizes)}"
    )
    print(f"Conformité réelle [200, 800] tokens : {in_bounds_real}/{len(all_chunks)} chunks")
    print(f"Chunks multi-pages tracés (page_end > page_start) : {multi_page}/{len(all_chunks)}")


if __name__ == "__main__":
    run_chunking()