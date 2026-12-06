import json
from pathlib import Path

from campus_ia.chunking import (
    HARD_MAX_TOKENS,
    MIN_TOKENS,
    detect_section,
    estimate_tokens,
    infer_domain,
    split_long_prose,
    split_markdown_table,
)


class _WordCountTokenizer:
    """Tokenizer déterministe léger pour tester le découpage sans téléchargement HF."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))


def test_chunks_jsonl_schema_and_token_bounds():
    chunks_path = Path("data/processed/chunks.jsonl")
    assert chunks_path.exists()
    chunks = [json.loads(line) for line in chunks_path.open("r", encoding="utf-8") if line.strip()]
    assert len(chunks) == 83

    required_keys = {
        "chunk_id",
        "doc_id",
        "domaine",
        "titre",
        "date_effet",
        "page_start",
        "page_end",
        "section",
        "nb_tokens",
        "text",
    }
    for ch in chunks:
        assert required_keys.issubset(ch.keys())
        assert MIN_TOKENS <= ch["nb_tokens"] <= 800
        assert ch["page_start"] <= ch["page_end"]
        assert ch["text"].strip() != ""


def test_chunking_helpers_domain_section_and_splits():
    tok = _WordCountTokenizer()
    assert estimate_tokens("Bonjour UFHB Master") == 4
    assert infer_domain("DECRET-ORG-2023", "Titre I", "Texte") == "gouvernance_organisation"
    assert infer_domain("PORTAIL", "Inscription", "Procédure d'inscription") == "inscription_scolarite"
    assert infer_domain("PORTAIL", "Stages", "Service des stages et insertion") == "stages_insertion"

    sec = detect_section("Ligne normale\nTITRE II : ORGANISATION\nSuite", "Intro")
    assert sec.startswith("TITRE II")

    # Grand tableau -> découpage en sous-tableaux en répétant l'en-tête
    header = "| UE | Credits |\n| --- | --- |"
    rows = "\n".join(f"| UE_{i} | {i} |" for i in range(180))
    sub_tables = split_markdown_table(f"{header}\n{rows}", tok)
    assert len(sub_tables) >= 2
    for st in sub_tables:
        assert st.startswith("| UE | Credits |")

    # Long texte -> plusieurs segments bornés sous HARD_MAX_TOKENS
    long_text = " ".join(["reglement"] * 900)
    parts = split_long_prose(long_text, tok)
    assert len(parts) >= 2
    for p in parts:
        assert len(tok.encode(p)) <= HARD_MAX_TOKENS
