from pathlib import Path

from campus_ia.monitoring import (
    anonymize_query_hash,
    compute_operational_kpis,
    compute_psi,
    log_api_event,
    run_drift_simulation_and_report,
)


def test_anonymized_logging_and_kpis(tmp_path: Path):
    log_file = tmp_path / "api_requests.jsonl"
    raw_q = "Mon matricule est 2026-UFHB-9999, quelle est ma note ?"
    h = anonymize_query_hash(raw_q)
    assert h != raw_q
    assert len(h) == 16

    log_api_event(raw_q, "HORS_PERIMETRE", 0.96, "OUT_OF_SCOPE", 12.5, 0, "guardrail_intent", log_path=log_file)
    log_api_event("Conditions L1 ?", "INSCRIPTION", 0.91, "ANSWERED", 240.0, 3, "llm:qwen", log_path=log_file)

    content = log_file.read_text(encoding="utf-8")
    assert "2026-UFHB-9999" not in content

    kpis = compute_operational_kpis(log_path=log_file)
    assert kpis["total_requests"] == 2
    assert kpis["refusal_rate"] == 0.5
    assert kpis["injection_block_rate"] == 0.0
    assert kpis["median_latency_ms"] > 0


def test_psi_and_drift_report_generation(tmp_path: Path):
    base = {"INSCRIPTION": 50, "EXAMENS": 50}
    same = {"INSCRIPTION": 50, "EXAMENS": 50}
    stable = compute_psi(base, same, labels=["INSCRIPTION", "EXAMENS"])
    assert stable["psi_total"] == 0.0
    assert stable["severity"] == "STABLE"

    shifted = {"INSCRIPTION": 5, "EXAMENS": 95}
    drift = compute_psi(base, shifted, labels=["INSCRIPTION", "EXAMENS"])
    assert drift["psi_total"] >= 0.25
    assert drift["severity"] == "DERIVE_CRITIQUE"

    out_json = tmp_path / "surv.json"
    out_md = tmp_path / "surv.md"
    report = run_drift_simulation_and_report(log_path=tmp_path / "missing.jsonl", out_json=out_json, out_md=out_md)
    assert out_json.exists()
    assert out_md.exists()
    assert report["drift_sample_size"] == 20
    assert "psi_total" in report["psi"]
