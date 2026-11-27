from pathlib import Path
from campus_ia.retriever import HybridRetriever, tokenize_fr


def test_tokenize_fr_removes_accents_and_stopwords():
    tokens = tokenize_fr("Où se trouve le Service de la Pédagogie de l'UFHB ?")
    assert "pedagogie" in tokens
    assert "service" in tokens
    assert "ufhb" not in tokens


def test_hybrid_retriever_search_and_filter():
    retriever = HybridRetriever(
        chunks_path=Path("data/processed/chunks.jsonl"),
        index_dir=Path("data/index"),
    )
    retriever.build_or_load_index(force_rebuild=False)
    assert len(retriever.chunks) == 83

    hits = retriever.search("Service des Stages et de l'Insertion Professionnelle", top_k=3, mode="hybrid")
    assert len(hits) == 3
    assert hits[0]["score"] >= hits[1]["score"] >= hits[2]["score"]

    filtered = retriever.search("formation", top_k=3, mode="hybrid", domaine_filter="offre_formation")
    assert all(h["domaine"] == "offre_formation" for h in filtered)
