import json
from pathlib import Path

from campus_ia.generation import CampusRAGGenerator, IntentRouter
from campus_ia.retriever import HybridRetriever


class _NoOpIntentRouter(IntentRouter):
    def predict(self, question: str) -> tuple[str, float]:
        return "CURSUS_LMD", 0.90


def test_non_regression_20_reference_questions(tmp_path: Path):
    """Test de non-régression sur 20 questions de référence ancrées (Jalon 3)."""
    ref_path = Path("eval/questions_ref.jsonl")
    assert ref_path.exists()
    ref_questions = [
        json.loads(line)
        for line in ref_path.open("r", encoding="utf-8")
        if line.strip()
    ]
    grounded_20 = [q for q in ref_questions if q.get("chunks_justificatifs")][:20]
    assert len(grounded_20) == 20

    retriever = HybridRetriever(
        chunks_path=Path("data/processed/chunks.jsonl"),
        index_dir=tmp_path / "bm25_only",
    )
    retriever.build_or_load_index(force_rebuild=False, build_dense=False)

    hits_at_5 = 0
    for q in grounded_20:
        results = retriever.search(q["question"], top_k=5, mode="bm25")
        assert len(results) == 5
        gold = set(q["chunks_justificatifs"])
        if gold & {r["chunk_id"] for r in results}:
            hits_at_5 += 1
        for r in results:
            assert r["chunk_id"]
            assert r["doc_id"]
            assert "date_effet" in r

    recall_at_5 = hits_at_5 / len(grounded_20)
    assert recall_at_5 >= 0.85, f"Régression Recall@5 détectée : {recall_at_5:.4f}"

    # Vérification non-régression du pipeline RAG complet (LLM déterministe)
    rag = CampusRAGGenerator(
        retriever=retriever,
        intent_router=_NoOpIntentRouter(),
        build_dense=False,
        min_dense_sim=0.0,
        min_lexical_overlap=0.10,
    )
    rag._post_chat_completion = lambda sys_p, usr_p, max_tokens=450: "Réponse vérifiée selon l'extrait officiel [1]."

    for q in grounded_20:
        resp = rag.answer(q["question"], top_k=3, retrieval_mode="bm25")
        assert resp.status == "ANSWERED"
        assert resp.citations_valid is True
        assert len(resp.citations) == 3
