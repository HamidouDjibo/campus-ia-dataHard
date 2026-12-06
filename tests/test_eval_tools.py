import csv
import sys
from pathlib import Path

from campus_ia.tools import calendrier_universitaire

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from compute_iaa import compute_cohen_kappa, evaluate_annotation_csv  # noqa: E402
from run_jalon2_eval import evaluate_rag_and_traps  # noqa: E402


def test_calendar_supports_composite_semesters():
    res = calendrier_universitaire(categorie="examens", semestre="S2")
    ids = {ev["id"] for ev in res["evenements"]}
    assert "EX-07" in ids
    assert "EX-08" in ids  # Session de rattrapage S1-S2


def test_cohen_kappa_and_csv_iaa(tmp_path: Path):
    perfect = compute_cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0])
    assert perfect["raw_agreement"] == 1.0
    assert perfect["cohen_kappa"] == 1.0

    csv_path = tmp_path / "ann.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["qid", "annotateur_1_fidele", "annotateur_2_fidele"])
        w.writeheader()
        w.writerow({"qid": "Q1", "annotateur_1_fidele": "oui", "annotateur_2_fidele": "oui"})
        w.writerow({"qid": "Q2", "annotateur_1_fidele": "oui", "annotateur_2_fidele": "non"})
        w.writerow({"qid": "Q3", "annotateur_1_fidele": "non", "annotateur_2_fidele": "non"})
        w.writerow({"qid": "Q4", "annotateur_1_fidele": "oui", "annotateur_2_fidele": "oui"})

    out_json = tmp_path / "iaa.json"
    metrics = evaluate_annotation_csv(csv_path=csv_path, out_json=out_json)
    assert out_json.exists()
    assert metrics["n_annotated"] == 4
    assert metrics["raw_agreement"] == 0.75


def test_run_jalon2_eval_guardrails_mode(tmp_path: Path):
    out_metrics = tmp_path / "rag_eval.json"
    out_csv = tmp_path / "ann_30.csv"
    summary = evaluate_rag_and_traps(
        out_metrics=out_metrics,
        out_annotation_csv=out_csv,
        doc_limit=5,
        trap_limit=5,
        mode="guardrails",
    )
    assert out_metrics.exists()
    assert out_csv.exists()
    assert summary["documented_count"] == 5
    assert summary["trap_count"] == 5
