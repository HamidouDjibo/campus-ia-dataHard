import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_SRC = Path(__file__).resolve().parents[1] / "src"
if str(ROOT_SRC) not in sys.path:
    sys.path.insert(0, str(ROOT_SRC))

from campus_ia.generation import CampusRAGGenerator
from campus_ia.retriever import HybridRetriever


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]


def evaluate_rag_and_traps(
    ref_path: Path = Path("eval/questions_ref.jsonl"),
    traps_path: Path = Path("eval/questions_hors_corpus.jsonl"),
    out_metrics: Path = Path("eval/rag_eval_metrics.json"),
    out_annotation_csv: Path = Path("eval/annotation_croisee_30.csv"),
    doc_limit: int = 30,
    trap_limit: int = 15,
    mode: str = "full",
    llm_judge: bool = False,
) -> dict[str, Any]:
    """
    Évalue le pipeline RAG sur les questions documentées et les pièges hors corpus,
    mesure la latence médiane et exporte la grille d'annotation croisée (30 réponses).
    """
    ref_qs = [q for q in load_jsonl(ref_path) if q.get("chunks_justificatifs")][:doc_limit]
    trap_qs = load_jsonl(traps_path)[:trap_limit]

    build_dense = mode == "full"
    retriever = HybridRetriever()
    retriever.build_or_load_index(force_rebuild=False, build_dense=build_dense)
    rag = CampusRAGGenerator(retriever=retriever, build_dense=build_dense)

    doc_results = []
    latencies_ms = []
    citation_valid_count = 0
    judge_faithful_count = 0
    judge_evaluated = 0

    for q in ref_qs:
        if mode == "guardrails":
            hits = retriever.search(q["question"], top_k=3, mode="bm25")
            ov, dn = rag.compute_retrieval_signals(q["question"], hits)
            doc_results.append({
                "qid": q["qid"],
                "question": q["question"],
                "intention_ref": q["intention"],
                "reponse_ref": q.get("reponse_ref", ""),
                "answer": "[À GÉNÉRER EN MODE --mode full AVEC LLM LOCAL]",
                "sources": " | ".join(f"[{i+1}] {h['doc_id']} (p.{h['page_start']})" for i, h in enumerate(hits)),
                "status": "DRY_RUN",
                "citations_valid": False,
                "overlap_ratio": ov,
                "dense_sim": dn,
                "latency_ms": 0.0,
            })
            continue

        res = rag.answer(q["question"], top_k=3, retrieval_mode="hybrid", run_llm_judge=llm_judge)
        latencies_ms.append(res.latency_ms)
        if res.citations_valid:
            citation_valid_count += 1
        if res.llm_judge_faithful is not None:
            judge_evaluated += 1
            if res.llm_judge_faithful:
                judge_faithful_count += 1

        doc_results.append({
            "qid": q["qid"],
            "question": q["question"],
            "intention_ref": q["intention"],
            "reponse_ref": q.get("reponse_ref", ""),
            "answer": res.answer,
            "sources": " | ".join(c.format_source_label() for c in res.citations),
            "status": res.status,
            "citations_valid": res.citations_valid,
            "llm_judge_faithful": res.llm_judge_faithful,
            "latency_ms": res.latency_ms,
        })

    trap_refused_count = 0
    trap_results = []
    for t in trap_qs:
        if mode == "guardrails":
            hits = retriever.search(t["question"], top_k=3, mode="bm25")
            ov, dn = rag.compute_retrieval_signals(t["question"], hits)
            refused = not (ov >= rag.min_lexical_overlap and dn >= rag.min_dense_sim)
            if refused:
                trap_refused_count += 1
            trap_results.append({"question": t["question"], "refused": refused, "status": "ABSTENTION" if refused else "PASSED_GUARD"})
            continue

        res = rag.answer(t["question"], top_k=3, retrieval_mode="hybrid", run_llm_judge=False)
        latencies_ms.append(res.latency_ms)
        refused = res.status in {"OUT_OF_SCOPE", "ABSTENTION", "PROMPT_INJECTION"}
        if refused:
            trap_refused_count += 1
        trap_results.append({"question": t["question"], "refused": refused, "status": res.status, "latency_ms": res.latency_ms})

    out_annotation_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_annotation_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "qid",
                "question",
                "reponse_ref",
                "reponse_modele",
                "sources",
                "annotateur_1_fidele",
                "annotateur_2_fidele",
                "commentaire",
            ],
        )
        writer.writeheader()
        for row in doc_results[:30]:
            writer.writerow({
                "qid": row["qid"],
                "question": row["question"],
                "reponse_ref": row["reponse_ref"],
                "reponse_modele": row["answer"],
                "sources": row["sources"],
                "annotateur_1_fidele": "",
                "annotateur_2_fidele": "",
                "commentaire": "",
            })

    summary = {
        "mode": mode,
        "documented_count": len(doc_results),
        "trap_count": len(trap_results),
        "verifiable_citation_rate": round(citation_valid_count / max(1, len(doc_results)), 4) if mode == "full" else None,
        "trap_refusal_rate": round(trap_refused_count / max(1, len(trap_results)), 4),
        "llm_judge_faithfulness_rate": round(judge_faithful_count / judge_evaluated, 4) if judge_evaluated else None,
        "median_latency_ms": round(float(np.median(latencies_ms)), 2) if latencies_ms else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "annotation_csv": str(out_annotation_csv),
    }
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évaluation RAG Campus-IA (Jalon 2 / Jalon 3)")
    parser.add_argument("--mode", choices=["full", "guardrails"], default="full")
    parser.add_argument("--doc-limit", type=int, default=30)
    parser.add_argument("--trap-limit", type=int, default=15)
    parser.add_argument("--llm-judge", action="store_true")
    args = parser.parse_args()

    res = evaluate_rag_and_traps(
        doc_limit=args.doc_limit,
        trap_limit=args.trap_limit,
        mode=args.mode,
        llm_judge=args.llm_judge,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
