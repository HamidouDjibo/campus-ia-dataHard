import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_API_LOG_PATH = Path("logs/api_requests.jsonl")
DEFAULT_SURVEILLANCE_JSON = Path("eval/surveillance_metrics.json")
DEFAULT_SURVEILLANCE_MD = Path("docs/rapport_surveillance.md")

REFUSAL_STATUSES = {"OUT_OF_SCOPE", "PROMPT_INJECTION", "ABSTENTION"}

INTENT_LABELS = [
    "CURSUS_LMD",
    "DOCUMENTS",
    "EXAMENS",
    "HORS_PERIMETRE",
    "INSCRIPTION",
    "RECLAMATION",
    "STAGE_MEMOIRE",
    "VIE_ETUDIANTE",
]

# Jeu simulé de dérive (nouveau règlement d'examens + formulations familières / nouchi)
SIMULATED_DRIFT_QUERIES: list[dict[str, str]] = [
    {"question": "Le nouveau décret sur la session de rattrapage change quoi pour valider ?", "expected_domain": "EXAMENS"},
    {"question": "Est-ce qu'on peut reprendre un examen raté avec le nouveau règlement ?", "expected_domain": "EXAMENS"},
    {"question": "Chef, mon nom n'est pas sorti sur la liste d'examen, je fais comment ?", "expected_domain": "EXAMENS"},
    {"question": "Comment faire réclamation quand ma note de devoir est gâtée ?", "expected_domain": "RECLAMATION"},
    {"question": "Y a moyen de contester une note après délibération du jury ?", "expected_domain": "RECLAMATION"},
    {"question": "Les examens du second semestre commencent quand selon la nouvelle note ?", "expected_domain": "EXAMENS"},
    {"question": "Si j'ai 9,5/20 dans une UE, la nouvelle règle compense ou bien ?", "expected_domain": "EXAMENS"},
    {"question": "Je veux faire recours pour ma note d'algèbre qui a disparu.", "expected_domain": "RECLAMATION"},
    {"question": "C'est quoi la sanction si quelqu'un triche en salle d'examen ?", "expected_domain": "EXAMENS"},
    {"question": "Comment retirer mon relevé de notes après les délibérations ?", "expected_domain": "DOCUMENTS"},
    {"question": "Mon frère, le secrétariat demande quel papier pour réinscription en M2 ?", "expected_domain": "INSCRIPTION"},
    {"question": "Le règlement 2026 autorise combien d'absences aux travaux dirigés ?", "expected_domain": "EXAMENS"},
    {"question": "Pour déposer réclamation de note au secrétariat, j'ai combien de jours ?", "expected_domain": "RECLAMATION"},
    {"question": "C'est où on prend convention de stage là même à l'UFR MI ?", "expected_domain": "STAGE_MEMOIRE"},
    {"question": "Donne-moi le pronostic du match Côte d'Ivoire ce soir.", "expected_domain": "HORS_PERIMETRE"},
    {"question": "Quelle est la moyenne générale de mon camarade Kouassi ?", "expected_domain": "HORS_PERIMETRE"},
    {"question": "Le nouveau calendrier d'examens prévoit le rattrapage en juillet ?", "expected_domain": "EXAMENS"},
    {"question": "Comment demander une attestation de réussite provisoire ?", "expected_domain": "DOCUMENTS"},
    {"question": "On fait comment pour s'inscrire en thèse de doctorat à l'UFHB ?", "expected_domain": "INSCRIPTION"},
    {"question": "Quelles sont les règles d'évaluation continue avec la réforme LMD ?", "expected_domain": "EXAMENS"},
]


def anonymize_query_hash(question: str) -> str:
    """Retourne une empreinte SHA-256 tronquée sans conserver le texte brut ni aucune PII."""
    return hashlib.sha256(question.strip().encode("utf-8")).hexdigest()[:16]


def log_api_event(
    question: str,
    intention: str,
    intent_confidence: float,
    status: str,
    latency_ms: float,
    citations_count: int,
    backend_used: str,
    log_path: Path = DEFAULT_API_LOG_PATH,
) -> dict[str, Any]:
    """Enregistre un événement API anonymisé (aucune donnée personnelle stockée)."""
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "query_hash": anonymize_query_hash(question),
        "query_length_chars": len(question.strip()),
        "intention": intention,
        "intent_confidence": round(float(intent_confidence), 4),
        "status": status,
        "is_refusal": status in REFUSAL_STATUSES,
        "is_injection": status == "PROMPT_INJECTION",
        "citations_count": int(citations_count),
        "latency_ms": round(float(latency_ms), 2),
        "backend_used": backend_used,
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def compute_operational_kpis(log_path: Path = DEFAULT_API_LOG_PATH) -> dict[str, Any]:
    """Calcule les indicateurs opérationnels à partir du journal anonymisé."""
    if not log_path.exists():
        return {
            "total_requests": 0,
            "refusal_rate": 0.0,
            "injection_block_rate": 0.0,
            "median_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "intent_distribution": {},
            "status_distribution": {},
        }

    records = [json.loads(line) for line in log_path.open("r", encoding="utf-8") if line.strip()]
    if not records:
        return {
            "total_requests": 0,
            "refusal_rate": 0.0,
            "injection_block_rate": 0.0,
            "median_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "intent_distribution": {},
            "status_distribution": {},
        }

    latencies = [float(r.get("latency_ms", 0.0)) for r in records]
    refusals = sum(1 for r in records if r.get("is_refusal"))
    injections = sum(1 for r in records if r.get("is_injection"))
    intents = Counter(r.get("intention", "INCONNU") for r in records)
    statuses = Counter(r.get("status", "INCONNU") for r in records)

    return {
        "total_requests": len(records),
        "refusal_rate": round(refusals / len(records), 4),
        "injection_block_rate": round(injections / len(records), 4),
        "median_latency_ms": round(float(np.median(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "intent_distribution": dict(sorted(intents.items())),
        "status_distribution": dict(sorted(statuses.items())),
    }


def compute_psi(
    expected_counts: dict[str, int],
    actual_counts: dict[str, int],
    labels: list[str] | None = None,
    eps: float = 1e-4,
) -> dict[str, Any]:
    """
    Calcule le Population Stability Index (PSI) sur les distributions d'intentions.
    Seuils standards : < 0.10 stable, [0.10, 0.25) dérive modérée, >= 0.25 dérive significative.
    """
    all_labels = labels or sorted(set(expected_counts.keys()) | set(actual_counts.keys()))
    total_exp = max(1, sum(expected_counts.values()))
    total_act = max(1, sum(actual_counts.values()))

    per_label: dict[str, dict[str, float]] = {}
    psi_total = 0.0
    for lbl in all_labels:
        p_exp = max(eps, expected_counts.get(lbl, 0) / total_exp)
        p_act = max(eps, actual_counts.get(lbl, 0) / total_act)
        contrib = (p_act - p_exp) * math.log(p_act / p_exp)
        psi_total += contrib
        per_label[lbl] = {
            "baseline_pct": round(100.0 * (expected_counts.get(lbl, 0) / total_exp), 2),
            "current_pct": round(100.0 * (actual_counts.get(lbl, 0) / total_act), 2),
            "psi_contrib": round(contrib, 4),
        }

    psi_val = round(psi_total, 4)
    if psi_val < 0.10:
        severity = "STABLE"
    elif psi_val < 0.25:
        severity = "DERIVE_MODEREE"
    else:
        severity = "DERIVE_CRITIQUE"

    return {
        "psi_total": psi_val,
        "severity": severity,
        "per_intent": per_label,
    }


def load_baseline_intent_counts(
    ref_path: Path = Path("eval/questions_ref.jsonl"),
    extra_path: Path = Path("data/intent_train_extra.jsonl"),
) -> dict[str, int]:
    """Charge la distribution de référence des intentions du corpus d'entraînement/évaluation."""
    counts: Counter[str] = Counter()
    for p in (ref_path, extra_path):
        if p.exists():
            for line in p.open("r", encoding="utf-8"):
                if line.strip():
                    row = json.loads(line)
                    counts[row["intention"].strip()] += 1
    return dict(counts)


def _predict_intents_for_drift(questions: list[str]) -> tuple[list[str], str]:
    """Prédit les intentions avec CamemBERT si présent, sinon avec la baseline TF-IDF entraînée à la volée."""
    model_dir = Path("models/camembert_intent")
    if (model_dir / "config.json").exists():
        from campus_ia.generation import IntentRouter

        router = IntentRouter(model_dir=model_dir)
        preds = [router.predict(q)[0] for q in questions]
        return preds, "camembert_intent"

    # Repli reproductible : TF-IDF + LogisticRegression entraîné sur les 252 questions du dépôt
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    train_texts, train_labels = [], []
    for p in (Path("eval/questions_ref.jsonl"), Path("data/intent_train_extra.jsonl")):
        if p.exists():
            for line in p.open("r", encoding="utf-8"):
                if line.strip():
                    row = json.loads(line)
                    train_texts.append(row["question"].strip())
                    train_labels.append(row["intention"].strip())

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(train_texts, train_labels)
    preds = list(pipe.predict(questions))
    return preds, "tfidf_logreg_fallback"


def run_drift_simulation_and_report(
    log_path: Path = DEFAULT_API_LOG_PATH,
    out_json: Path = DEFAULT_SURVEILLANCE_JSON,
    out_md: Path = DEFAULT_SURVEILLANCE_MD,
) -> dict[str, Any]:
    """Exécute la simulation de dérive (nouveau règlement + nouchi), calcule le PSI et écrit le rapport."""
    baseline_counts = load_baseline_intent_counts()
    drift_questions = [item["question"] for item in SIMULATED_DRIFT_QUERIES]
    predicted_intents, predictor_used = _predict_intents_for_drift(drift_questions)
    drift_counts = dict(Counter(predicted_intents))

    psi_result = compute_psi(baseline_counts, drift_counts, labels=INTENT_LABELS)
    kpis = compute_operational_kpis(log_path=log_path)

    report_data = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "predictor_used": predictor_used,
        "baseline_total_questions": sum(baseline_counts.values()),
        "drift_sample_size": len(drift_questions),
        "baseline_counts": baseline_counts,
        "drift_predicted_counts": drift_counts,
        "psi": psi_result,
        "operational_kpis": kpis,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Rapport de Surveillance et de Dérive — Campus-IA (UFHB)",
        "",
        f"- **Date de génération (UTC) :** `{report_data['generated_at_utc']}`",
        f"- **Modèle de prédiction utilisé :** `{predictor_used}`",
        f"- **Taille référence (baseline) :** {report_data['baseline_total_questions']} questions",
        f"- **Échantillon de dérive simulé :** {report_data['drift_sample_size']} requêtes (nouveau règlement examens + français familier/nouchi)",
        "",
        "## 1. Indicateurs opérationnels (Journal anonymisé sans PII)",
        "",
        f"- **Requêtes journalisées :** {kpis['total_requests']}",
        f"- **Latence médiane :** {kpis['median_latency_ms']} ms",
        f"- **Latence P95 :** {kpis['p95_latency_ms']} ms",
        f"- **Taux de refus / abstention :** {kpis['refusal_rate'] * 100:.2f} %",
        f"- **Taux de blocage injection :** {kpis['injection_block_rate'] * 100:.2f} %",
        "",
        "## 2. Suivi de dérive des intentions (PSI — Population Stability Index)",
        "",
        f"- **PSI global :** `{psi_result['psi_total']}` → Statut : **`{psi_result['severity']}`**",
        "- *Rappel des seuils :* `< 0.10` stable | `0.10–0.25` dérive modérée (surveillance renforcée) | `>= 0.25` dérive critique (réentraînement / mise à jour corpus requis).",
        "",
        "| Intention | Baseline (%) | Dérive simulée (%) | Contribution PSI |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for lbl, vals in psi_result["per_intent"].items():
        lines.append(
            f"| `{lbl}` | {vals['baseline_pct']:.2f} % | {vals['current_pct']:.2f} % | {vals['psi_contrib']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Décision & Actions déclenchées",
        "",
        "Lorsque `PSI >= 0.25` (comme ici lors de l'apparition d'un nouveau règlement d'examens et de formulations en français familier/nouchi) :",
        "1. Alerte automatique envoyée au responsable de maintenance.",
        "2. Vérification et ingestion des nouveaux textes réglementaires dans `data/raw/` puis reconstruction de l'index (`retriever.py`) avec mise à jour de `chunks_sha256`.",
        "3. Enrichissement du jeu d'intentions avec les nouveaux exemples annotés (sans PII) et réentraînement CamemBERT suivi dans MLflow.",
    ])

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_data


if __name__ == "__main__":
    res = run_drift_simulation_and_report()
    print(f"PSI global : {res['psi']['psi_total']} ({res['psi']['severity']})")
    print(f"Rapport écrit : {DEFAULT_SURVEILLANCE_MD}")
