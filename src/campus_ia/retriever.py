import os
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import json
import re
import unicodedata
from pathlib import Path

import mlflow
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
EXPERIMENT_NAME = "campus-ia-retrieval"
RRF_K = 20
BM25_WEIGHT = 0.60
DENSE_WEIGHT = 0.40

FR_STOPWORDS = {
    "le", "la", "les", "de", "du", "des", "un", "une", "et", "ou", "en", "au", "aux",
    "est", "sont", "dans", "pour", "par", "sur", "avec", "sans", "sous", "vers",
    "qui", "que", "quoi", "dont", "ou", "quel", "quelle", "quels", "quelles",
    "comment", "combien", "pourquoi", "quand", "ce", "cet", "cette", "ces",
    "son", "sa", "ses", "leur", "leurs", "il", "elle", "ils", "elles", "on",
    "se", "ne", "pas", "plus", "tout", "tous", "toute", "toutes",
    "ufhb", "universite", "felix", "houphouet", "boigny",
}


def strip_accents(text: str) -> str:
    """Supprime les diacritiques pour harmoniser texte natif et texte issu de l'OCR."""
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )


def tokenize_fr(text: str) -> list[str]:
    """Tokenisation lexicale normalisée (sans accents ni mots vides) pour BM25."""
    clean = strip_accents(text.lower()).replace("’", "'")
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", clean)
    filtered = [t for t in tokens if len(t) > 1 and t not in FR_STOPWORDS]
    return filtered if filtered else tokens


class HybridRetriever:
    """Moteur de recherche hybride combinant BM25 (lexical) et Embeddings denses via RRF pondéré."""

    def __init__(
        self,
        chunks_path: Path = Path("data/processed/chunks.jsonl"),
        index_dir: Path = Path("data/index"),
        model_name: str = EMBEDDING_MODEL_NAME,
    ):
        self.chunks_path = chunks_path
        self.index_dir = index_dir
        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name)

        self.chunks: list[dict] = []
        self.bm25: BM25Okapi | None = None
        self.embeddings: np.ndarray | None = None

    def build_or_load_index(self, force_rebuild: bool = False) -> None:
        """Charge l'index depuis data/index/ s'il existe, sinon le construit et le sauvegarde."""
        meta_file = self.index_dir / "chunks_meta.json"
        emb_file = self.index_dir / "dense_embeddings.npy"

        if not force_rebuild and meta_file.exists() and emb_file.exists():
            self.chunks = json.loads(meta_file.read_text(encoding="utf-8"))
            self.embeddings = np.load(emb_file)
            tokenized_corpus = [
                tokenize_fr(f"{c.get('section', '')} {c['text']}")
                for c in self.chunks
            ]
            self.bm25 = BM25Okapi(tokenized_corpus)
            print(f"Index hybride chargé depuis {self.index_dir} ({len(self.chunks)} segments).")
            return

        self.chunks = [
            json.loads(line)
            for line in self.chunks_path.open("r", encoding="utf-8")
            if line.strip()
        ]
        print(f"Construction de l'index hybride sur {len(self.chunks)} segments...")

        # 1. Indexation lexicale BM25 (section + texte nettoyé)
        tokenized_corpus = [
            tokenize_fr(f"{c.get('section', '')} {c['text']}")
            for c in self.chunks
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Indexation vectorielle Dense (préfixe 'passage: ' requis par E5)
        passages = [
            f"passage: {c.get('section', '')} : {c['text']}"
            for c in self.chunks
        ]
        self.embeddings = self.encoder.encode(
            passages,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        # 3. Persistance sur disque
        self.index_dir.mkdir(parents=True, exist_ok=True)
        meta_file.write_text(json.dumps(self.chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        np.save(emb_file, self.embeddings)
        print(f"Index sauvegardé dans {self.index_dir} (shape embeddings={self.embeddings.shape}).")

    def _rank_bm25(self, query: str) -> list[tuple[int, float]]:
        """Retourne les indices des chunks triés par score BM25 décroissant."""
        assert self.bm25 is not None, "L'index doit être chargé avant la recherche."
        scores = self.bm25.get_scores(tokenize_fr(query))
        ranked_indices = np.argsort(scores)[::-1]
        return [(int(idx), float(scores[idx])) for idx in ranked_indices]

    def _rank_dense(self, query: str) -> list[tuple[int, float]]:
        """Retourne les indices des chunks triés par similarité cosinus décroissante."""
        assert self.embeddings is not None, "L'index doit être chargé avant la recherche."
        q_vec = self.encoder.encode(
            [f"query: {query}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        scores = self.embeddings @ q_vec
        ranked_indices = np.argsort(scores)[::-1]
        return [(int(idx), float(scores[idx])) for idx in ranked_indices]

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        domaine_filter: str | None = None,
    ) -> list[dict]:
        """
        Recherche les top_k segments les plus pertinents.
        Modes supportés : 'bm25', 'dense', 'hybrid' (fusion RRF pondérée).
        """
        bm25_ranked = self._rank_bm25(query)
        dense_ranked = self._rank_dense(query)

        if mode == "bm25":
            ordered = bm25_ranked
        elif mode == "dense":
            ordered = dense_ranked
        elif mode == "hybrid":
            rrf_scores: dict[int, float] = {}
            for rank, (idx, _) in enumerate(bm25_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + BM25_WEIGHT / (RRF_K + rank)
            for rank, (idx, _) in enumerate(dense_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + DENSE_WEIGHT / (RRF_K + rank)
            ordered = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        else:
            raise ValueError(f"Mode inconnu : {mode}. Utiliser 'bm25', 'dense' ou 'hybrid'.")

        if domaine_filter:
            ordered = [
                (idx, score)
                for idx, score in ordered
                if self.chunks[idx].get("domaine") == domaine_filter
            ]

        results = []
        for rank, (idx, score) in enumerate(ordered[:top_k], start=1):
            chunk = self.chunks[idx].copy()
            chunk["rank"] = rank
            chunk["score"] = round(score, 6)
            chunk["retrieval_mode"] = mode
            results.append(chunk)
        return results


def evaluate_retrieval(
    retriever: HybridRetriever,
    questions_path: Path = Path("eval/questions_ref.jsonl"),
    metrics_out_path: Path = Path("eval/retrieval_metrics.json"),
) -> dict:
    """Évalue BM25, Dense et Hybride (RRF) sur les 60 questions ancrées (Recall@k et MRR)."""
    questions = [
        json.loads(line)
        for line in questions_path.open("r", encoding="utf-8")
        if line.strip()
    ]
    grounded = [q for q in questions if q.get("chunks_justificatifs")]
    n_total_chunks = len(retriever.chunks)

    Path("mlruns").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    summary = {
        "grounded_questions_count": len(grounded),
        "corpus_chunks_count": n_total_chunks,
        "rrf_config": {"k": RRF_K, "bm25_weight": BM25_WEIGHT, "dense_weight": DENSE_WEIGHT},
        "modes": {},
        "hybrid_misses_top3": [],
    }

    print(f"\n=== BENCHMARK RETRIEVAL SUR {len(grounded)} QUESTIONS ANCRÉES ===")
    for mode in ("bm25", "dense", "hybrid"):
        hits_at_1, hits_at_3, hits_at_5 = [], [], []
        reciprocal_ranks = []

        for q in grounded:
            gold_ids = set(q["chunks_justificatifs"])
            ranked_results = retriever.search(q["question"], top_k=n_total_chunks, mode=mode)
            ranked_ids = [r["chunk_id"] for r in ranked_results]

            hit1 = int(bool(gold_ids & set(ranked_ids[:1])))
            hit3 = int(bool(gold_ids & set(ranked_ids[:3])))
            hit5 = int(bool(gold_ids & set(ranked_ids[:5])))
            hits_at_1.append(hit1)
            hits_at_3.append(hit3)
            hits_at_5.append(hit5)

            rr = 0.0
            best_rank = None
            for rank, cid in enumerate(ranked_ids, start=1):
                if cid in gold_ids:
                    rr = 1.0 / rank
                    best_rank = rank
                    break
            reciprocal_ranks.append(rr)

            if mode == "hybrid" and not hit3:
                summary["hybrid_misses_top3"].append(
                    {
                        "qid": q["qid"],
                        "intention": q["intention"],
                        "question": q["question"],
                        "gold_chunks": list(gold_ids),
                        "gold_rank": best_rank,
                        "top3_retrieved": ranked_ids[:3],
                    }
                )

        metrics = {
            "recall_at_1": round(float(np.mean(hits_at_1)), 4),
            "recall_at_3": round(float(np.mean(hits_at_3)), 4),
            "recall_at_5": round(float(np.mean(hits_at_5)), 4),
            "mrr": round(float(np.mean(reciprocal_ranks)), 4),
        }
        summary["modes"][mode] = metrics

        with mlflow.start_run(run_name=f"retrieval_{mode}_final"):
            mlflow.log_params(
                {
                    "mode": mode,
                    "embedding_model": retriever.model_name,
                    "rrf_k": RRF_K if mode == "hybrid" else "N/A",
                    "bm25_weight": BM25_WEIGHT if mode == "hybrid" else "N/A",
                    "dense_weight": DENSE_WEIGHT if mode == "hybrid" else "N/A",
                    "corpus_chunks": n_total_chunks,
                    "eval_queries": len(grounded),
                }
            )
            mlflow.log_metrics(metrics)

        print(
            f"Mode {mode.upper():<7} -> "
            f"Recall@1={metrics['recall_at_1']:.4f} | "
            f"Recall@3={metrics['recall_at_3']:.4f} | "
            f"Recall@5={metrics['recall_at_5']:.4f} | "
            f"MRR={metrics['mrr']:.4f}"
        )

    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nMétriques et diagnostic exportés dans {metrics_out_path} et mlruns/mlflow.db")
    print(f"Requêtes hybrides hors top-3 : {len(summary['hybrid_misses_top3'])}/{len(grounded)}")
    return summary


if __name__ == "__main__":
    retriever = HybridRetriever()
    retriever.build_or_load_index(force_rebuild=True)
    evaluate_retrieval(retriever)

    sample_query = "Où se trouve le SSIP et comment obtenir une convention de stage ?"
    print(f"\n=== TEST REQUÊTE HYBRIDE : '{sample_query}' ===")
    for hit in retriever.search(sample_query, top_k=3, mode="hybrid"):
        pages_lbl = (
            f"p.{hit['page_start']}"
            if hit["page_start"] == hit["page_end"]
            else f"p.{hit['page_start']}-{hit['page_end']}"
        )
        print(
            f"  #{hit['rank']} [{hit['chunk_id']}] ({pages_lbl}, domaine={hit['domaine']}, score={hit['score']}) -> {hit['section']}"
        )