import json
from pathlib import Path
import numpy as np
import pytest
from campus_ia.retriever import HybridRetriever, tokenize_fr


def test_tokenize_fr_removes_accents_and_stopwords():
    tokens = tokenize_fr("Où se trouve le Service de la Pédagogie de l'UFHB ?")
    assert "pedagogie" in tokens
    assert "service" in tokens
    assert "ufhb" not in tokens


def test_bm25_mode_is_lazy_and_does_not_load_dense_encoder():
    retriever = HybridRetriever(
        chunks_path=Path("data/processed/chunks.jsonl"),
        index_dir=Path("data/index"),
    )
    retriever.build_or_load_index(force_rebuild=False)
    hits = retriever.search("Service des Stages", top_k=3, mode="bm25")
    assert len(hits) == 3
    assert retriever._encoder is None


def test_hybrid_rrf_ranking_and_citation_metadata():
    retriever = HybridRetriever(
        chunks_path=Path("data/processed/chunks.jsonl"),
        index_dir=Path("data/index"),
    )
    retriever.build_or_load_index(force_rebuild=False)
    assert len(retriever.chunks) == 83
    assert retriever.manifest.get("num_chunks") == 83
    assert retriever.manifest.get("embedding_dim") == 384

    hits = retriever.search("Service des Stages et de l'Insertion Professionnelle", top_k=3, mode="hybrid")
    assert len(hits) == 3
    assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]
    for h in hits:
        for required_key in ("chunk_id", "doc_id", "page_start", "page_end", "section", "domaine", "text"):
            assert required_key in h


def test_domain_filter_and_unknown_domain():
    retriever = HybridRetriever(
        chunks_path=Path("data/processed/chunks.jsonl"),
        index_dir=Path("data/index"),
    )
    retriever.build_or_load_index(force_rebuild=False)

    filtered = retriever.search("formation", top_k=3, mode="hybrid", domaine_filter="offre_formation")
    assert len(filtered) > 0
    assert all(h["domaine"] == "offre_formation" for h in filtered)

    empty_domain = retriever.search("formation", top_k=3, mode="hybrid", domaine_filter="domaine_inexistant")
    assert empty_domain == []


def test_empty_query_and_invalid_mode():
    retriever = HybridRetriever(
        chunks_path=Path("data/processed/chunks.jsonl"),
        index_dir=Path("data/index"),
    )
    retriever.build_or_load_index(force_rebuild=False)

    assert retriever.search("", top_k=5, mode="hybrid") == []
    assert retriever.search("   ", top_k=5, mode="bm25") == []
    with pytest.raises(ValueError, match="Mode inconnu"):
        retriever.search("inscription", top_k=3, mode="invalid_mode")


def test_index_shape_mismatch_raises_error(tmp_path: Path):
    meta_file = tmp_path / "chunks_meta.json"
    emb_file = tmp_path / "dense_embeddings.npy"
    meta_file.write_text(json.dumps([{"chunk_id": "C1", "text": "test", "section": "S1"}]), encoding="utf-8")
    np.save(emb_file, np.zeros((3, 384), dtype=np.float32))

    broken = HybridRetriever(chunks_path=tmp_path / "missing.jsonl", index_dir=tmp_path)
    with pytest.raises(ValueError, match="Incohérence d'index"):
        broken.build_or_load_index(force_rebuild=False)
