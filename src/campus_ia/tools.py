import json
from pathlib import Path
from typing import Any

CALENDAR_PATH = Path("data/calendrier_universitaire.json")

TOOLS_JSON_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calcul_moyenne",
            "description": (
                "Calcule uniquement la moyenne générale pondérée par les crédits d'une liste d'UE. "
                "Ne statue pas sur les règles spécifiques de compensation d'une UFR."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "notes_ue": {
                        "type": "array",
                        "description": "Liste des Unités d'Enseignement avec intitulé, note sur 20 et crédits.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ue": {"type": "string"},
                                "note": {"type": "number", "minimum": 0, "maximum": 20},
                                "credits": {"type": "number", "minimum": 1},
                            },
                            "required": ["ue", "note", "credits"],
                        },
                    }
                },
                "required": ["notes_ue"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendrier_universitaire",
            "description": (
                "Consulte le calendrier universitaire d'exemple (données indicatives de démonstration : "
                "inscriptions, début des cours, congés, examens, session de rattrapage et soutenances de Master) "
                "par catégorie (inscription, cours, conges, examens, soutenance), semestre ou mot-clé."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categorie": {
                        "type": "string",
                        "enum": ["toutes", "inscription", "cours", "conges", "examens", "soutenance"],
                        "default": "toutes",
                    },
                    "semestre": {
                        "type": "string",
                        "enum": ["tous", "S1", "S2", "S1-S2"],
                        "default": "tous",
                    },
                    "mot_cle": {"type": "string", "default": ""},
                },
                "required": [],
            },
        },
    },
]


def calcul_moyenne(notes_ue: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcule la moyenne arithmétique pondérée par les crédits sans inventer de règle de jury."""
    if not notes_ue:
        return {"erreur": "Aucune Unité d'Enseignement fournie."}

    total_points = 0.0
    total_credits = 0.0
    ue_sous_10 = []

    for item in notes_ue:
        ue = str(item.get("ue", "UE"))
        note = float(item["note"])
        credits = float(item["credits"])
        if not (0.0 <= note <= 20.0) or credits <= 0:
            return {"erreur": f"Valeurs invalides pour {ue} : note={note}, credits={credits}."}
        total_points += note * credits
        total_credits += credits
        if note < 10.0:
            ue_sous_10.append({"ue": ue, "note": note, "credits": credits})

    moyenne = round(total_points / total_credits, 2)
    return {
        "moyenne_ponderee": moyenne,
        "total_credits": total_credits,
        "ue_inferieures_a_10": ue_sous_10,
        "note_reglementaire": (
            "Calcul purement arithmétique (somme(note * crédits) / somme(crédits)). "
            "Les règles de compensation et de validation dépendent du règlement pédagogique de chaque UFR."
        ),
    }


def calendrier_universitaire(
    categorie: str = "toutes",
    semestre: str = "tous",
    mot_cle: str = "",
    calendar_path: Path = CALENDAR_PATH,
) -> dict[str, Any]:
    """Interroge le fichier JSON du calendrier d'exemple."""
    if not calendar_path.exists():
        return {"erreur": f"Fichier calendrier introuvable : {calendar_path}"}

    data = json.loads(calendar_path.read_text(encoding="utf-8"))
    events = data.get("evenements", [])
    kw = mot_cle.strip().lower()

    filtered = []
    for ev in events:
        if categorie and categorie != "toutes" and ev.get("categorie") != categorie:
            continue
        ev_sem = ev.get("semestre", "")
        if semestre and semestre != "tous" and ev_sem != semestre and semestre not in ev_sem.split("-"):
            continue
        if kw and kw not in ev.get("evenement", "").lower():
            continue
        filtered.append(ev)

    return {
        "statut_donnees": data.get("statut_donnees", "EXEMPLE_NON_OFFICIEL"),
        "avertissement": data.get("avertissement", "Dates fournies à titre d'exemple."),
        "nombre_resultats": len(filtered),
        "evenements": filtered,
    }


TOOL_REGISTRY = {
    "calcul_moyenne": calcul_moyenne,
    "calendrier_universitaire": calendrier_universitaire,
}
