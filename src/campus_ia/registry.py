import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from campus_ia.generation import SYSTEM_PROMPT_RAG
from campus_ia.retriever import BM25_WEIGHT, DENSE_WEIGHT, EMBEDDING_MODEL_NAME, RRF_K

DEFAULT_TRACKING_URI = "sqlite:///mlruns/mlflow.db"
EXPERIMENT_REGISTRY_NAME = "campus-ia-production-registry"
REGISTERED_MODEL_NAME = "campus-ia-rag-config"


class CampusIARAGConfigModel(mlflow.pyfunc.PythonModel):
    """Wrapper MLflow PyFunc encapsulant la configuration RAG et les métadonnées de version."""

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        cfg_path = Path(context.artifacts["rag_config"])
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))

    def predict(self, context: mlflow.pyfunc.PythonModelContext, model_input: Any, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if hasattr(model_input, "to_dict"):
            rows = model_input.to_dict(orient="records")
        elif isinstance(model_input, list):
            rows = model_input
        else:
            rows = [{"question": str(model_input)}]
        return [{**self.config, "input": r} for r in rows]


def register_production_artifacts(
    tracking_uri: str = DEFAULT_TRACKING_URI,
    intent_metrics_path: Path = Path("eval/intent_metrics.json"),
    retrieval_metrics_path: Path = Path("eval/retrieval_metrics.json"),
    manifest_path: Path = Path("data/index/index_manifest.json"),
    out_summary_path: Path = Path("eval/registry_record.json"),
) -> dict[str, Any]:
    """
    Enregistre dans MLflow (Model Registry) le classifieur retenu et la configuration RAG de production
    (versions des modèles, index SHA-256, et empreinte de l'invite système).
    """
    Path("mlruns").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_REGISTRY_NAME)

    intent_metrics = json.loads(intent_metrics_path.read_text(encoding="utf-8")) if intent_metrics_path.exists() else {}
    retrieval_metrics = json.loads(retrieval_metrics_path.read_text(encoding="utf-8")) if retrieval_metrics_path.exists() else {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    prompt_sha256 = hashlib.sha256(SYSTEM_PROMPT_RAG.encode("utf-8")).hexdigest()[:16]
    rag_config = {
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "intent_classifier_model": intent_metrics.get("camembert", {}).get("model_name", "camembert-base"),
        "intent_test_f1_macro": intent_metrics.get("camembert", {}).get("test_f1_macro"),
        "embedding_model": manifest.get("embedding_model", EMBEDDING_MODEL_NAME),
        "chunks_sha256": manifest.get("chunks_sha256", "non_genere"),
        "num_chunks": manifest.get("num_chunks", 83),
        "rrf_k": RRF_K,
        "bm25_weight": BM25_WEIGHT,
        "dense_weight": DENSE_WEIGHT,
        "hybrid_recall_at_5": retrieval_metrics.get("modes", {}).get("hybrid", {}).get("recall_at_5"),
        "hybrid_mrr": retrieval_metrics.get("modes", {}).get("hybrid", {}).get("mrr"),
        "system_prompt_sha256": prompt_sha256,
        "system_prompt_version": "v2.1-cited-sanitized",
    }

    out_summary_path.parent.mkdir(parents=True, exist_ok=True)
    out_summary_path.write_text(json.dumps(rag_config, indent=2, ensure_ascii=False), encoding="utf-8")

    with mlflow.start_run(run_name="campus_ia_production_bundle") as run:
        mlflow.log_params({
            "intent_model": rag_config["intent_classifier_model"],
            "embedding_model": rag_config["embedding_model"],
            "chunks_sha256": rag_config["chunks_sha256"],
            "rrf_k": rag_config["rrf_k"],
            "bm25_weight": rag_config["bm25_weight"],
            "dense_weight": rag_config["dense_weight"],
            "system_prompt_sha256": prompt_sha256,
            "system_prompt_version": rag_config["system_prompt_version"],
        })
        if rag_config["intent_test_f1_macro"] is not None:
            mlflow.log_metric("intent_test_f1_macro", float(rag_config["intent_test_f1_macro"]))
        if rag_config["hybrid_recall_at_5"] is not None:
            mlflow.log_metric("hybrid_recall_at_5", float(rag_config["hybrid_recall_at_5"]))
        if rag_config["hybrid_mrr"] is not None:
            mlflow.log_metric("hybrid_mrr", float(rag_config["hybrid_mrr"]))

        if intent_metrics_path.exists():
            mlflow.log_artifact(str(intent_metrics_path), artifact_path="metrics")
        if retrieval_metrics_path.exists():
            mlflow.log_artifact(str(retrieval_metrics_path), artifact_path="metrics")

        artifacts = {"rag_config": str(out_summary_path)}
        local_intent_dir = Path("models/camembert_intent")
        if (local_intent_dir / "config.json").exists():
            mlflow.log_artifacts(str(local_intent_dir), artifact_path="camembert_intent_model")
            artifacts["camembert_intent_dir"] = str(local_intent_dir)

        model_info = mlflow.pyfunc.log_model(
            name="rag_config_bundle",
            python_model=CampusIARAGConfigModel(),
            artifacts=artifacts,
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        client = MlflowClient(tracking_uri=tracking_uri)
        versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
        latest_version = max((int(v.version) for v in versions), default=1)

        rag_config["mlflow_run_id"] = run.info.run_id
        rag_config["model_uri"] = model_info.model_uri
        rag_config["registered_model_name"] = REGISTERED_MODEL_NAME
        rag_config["registered_model_version"] = str(latest_version)

    out_summary_path.write_text(json.dumps(rag_config, indent=2, ensure_ascii=False), encoding="utf-8")
    return rag_config


if __name__ == "__main__":
    rec = register_production_artifacts()
    print(f"Enregistré dans MLflow : {rec.get('registered_model_name')} v{rec.get('registered_model_version')}")
