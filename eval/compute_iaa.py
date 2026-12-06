import csv
import json
from pathlib import Path
from typing import Any


def _normalize_label(raw: str) -> int:
    val = raw.strip().lower()
    if val in {"1", "oui", "o", "yes", "y", "true", "fidele", "fidèle"}:
        return 1
    if val in {"0", "non", "n", "no", "false", "infidele", "infidèle"}:
        return 0
    raise ValueError(f"Annotation invalide '{raw}'. Utilisez oui/non ou 1/0.")


def compute_cohen_kappa(labels_1: list[int], labels_2: list[int]) -> dict[str, Any]:
    """Calcule le pourcentage d'accord brut et le Kappa de Cohen entre deux annotateurs."""
    if len(labels_1) != len(labels_2) or not labels_1:
        raise ValueError("Les deux listes d'annotations doivent être non vides et de même taille.")

    n = len(labels_1)
    agree = sum(1 for a, b in zip(labels_1, labels_2) if a == b)
    po = agree / n

    p1_yes = sum(labels_1) / n
    p2_yes = sum(labels_2) / n
    p1_no = 1.0 - p1_yes
    p2_no = 1.0 - p2_yes
    pe = (p1_yes * p2_yes) + (p1_no * p2_no)

    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if po == 1.0 else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)

    return {
        "n_annotated": n,
        "raw_agreement": round(po, 4),
        "cohen_kappa": round(kappa, 4),
        "annotator_1_positive_rate": round(p1_yes, 4),
        "annotator_2_positive_rate": round(p2_yes, 4),
    }


def evaluate_annotation_csv(
    csv_path: Path = Path("eval/annotation_croisee_30.csv"),
    out_json: Path = Path("eval/iaa_metrics.json"),
) -> dict[str, Any]:
    """Lit la feuille d'annotation croisée remplie par 2 binômes et exporte l'accord."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Fichier d'annotation introuvable : {csv_path}")

    labels_1, labels_2 = [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            a1 = (row.get("annotateur_1_fidele") or "").strip()
            a2 = (row.get("annotateur_2_fidele") or "").strip()
            if a1 and a2:
                labels_1.append(_normalize_label(a1))
                labels_2.append(_normalize_label(a2))

    metrics = compute_cohen_kappa(labels_1, labels_2)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    res = evaluate_annotation_csv()
    print(json.dumps(res, indent=2, ensure_ascii=False))
