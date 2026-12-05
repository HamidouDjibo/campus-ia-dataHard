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
                "Calcule la moyenne générale pondérée par les crédits (ECTS) d'un étudiant "
                "et détermine la décision de validation LMD (Admis, Compensé ou Ajourné)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "notes_ue": {
                        "type": "array",
                        "description": "Liste des Unités d'Enseignement avec nom, note sur 20 et nombre de crédits.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "ue": {"type": "string", "description": "Intitulé ou code de l'UE"},
                                "note": {"type": "number", "minimum": 0, "maximum": 20},
                                "credits": {"type": "number", "minimum": 1},
                            },
                            "required": ["ue", "note", "credits"],
                        },
                    },
                    "seuil_validation": {
                        "type": "number",
                        "default": 10.0,
                        "description": "Moyenne minimale requise sur 20 pour valider le semestre ou l'année (10.0 en LMD).",
                    },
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
                "Consulte les dates clés officielles du calendrier universitaire de l'UFHB "
                "(inscriptions, rentrée, cours, congés, examens, rattrapages, soutenances)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categorie": {
                        "type": "string",
                        "enum": ["toutes", "inscription", "cours", "conges", "examens", "soutenance"],
                        "default": "toutes",
                        "description": "Catégorie d'événement recherchée.",
                    },
                    "semestre": {
                        "type": "string",
                        "enum": ["tous", "S1", "S2", "S1-S2"],
                        "default": "tous",
                        "description": "Filtre optionnel par semestre académique.",
                    },
                    "mot_cle": {
                        "type": "string",
                        "default": "",
                        "description": "Mot-clé libre pour filtrer l'intitulé de l'événement (ex: rattrapage, soutenance, bacheliers).",
                    },
                },
                "required": [],
            },
        },
    },
]


def calcul_moyenne(notes_ue: list[dict[str, Any]], seuil_validation: float = 10.0) -> dict[str, Any]:
    """Calcule la moyenne pondérée par les crédits et applique les règles de validation LMD."""
    if not notes_ue:
        return {"erreur": "Aucune Unité d'Enseignement fournie pour le calcul."}

    total_points = 0.0
    total_credits = 0.0
    credits_acquis = 0.0
    ue_non_validees = []
    note_eliminatoire = False

    for item in notes_ue:
        ue = str(item.get("ue", "UE"))
        note = float(item["note"])
        credits = float(item["credits"])
        if not (0.0 <= note <= 20.0) or credits <= 0:
            return {"erreur": f"Valeurs invalides pour {ue} : note={note}, credits={credits}."}

        total_points += note * credits
        total_credits += credits
        if note >= seuil_validation:
            credits_acquis += credits
        else:
            ue_non_validees.append({"ue": ue, "note": note, "credits": credits})
        if note < 5.0:
            note_eliminatoire = True

    moyenne = round(total_points / total_credits, 2)

    if moyenne >= seuil_validation and not ue_non_validees:
        decision = "ADMIS (Validation directe de toutes les UE)"
        statut = "ADMIS"
    elif moyenne >= seuil_validation and not note_eliminatoire:
        decision = "ADMIS PAR COMPENSATION LMD (Moyenne >= 10/20 sans note éliminatoire < 5/20)"
        statut = "ADMIS_COMPENSATION"
    elif moyenne >= seuil_validation and note_eliminatoire:
        decision = "AJOURNÉ (Note éliminatoire < 5/20 bloquant la compensation LMD)"
        statut = "AJOURNE"
    else:
        decision = f"AJOURNÉ (Moyenne {moyenne}/20 inférieure au seuil de {seuil_validation}/20)"
        statut = "AJOURNE"

    return {
        "moyenne_ponderee": moyenne,
        "total_credits": total_credits,
        "credits_valides_directement": credits_acquis,
        "ue_a_rattraper": ue_non_validees,
        "statut": statut,
        "decision": decision,
    }


def calendrier_universitaire(
    categorie: str = "toutes",
    semestre: str = "tous",
    mot_cle: str = "",
    calendar_path: Path = CALENDAR_PATH,
) -> dict[str, Any]:
    """Interroge le fichier JSON du calendrier universitaire de l'UFHB."""
    if not calendar_path.exists():
        return {"erreur": f"Fichier calendrier introuvable : {calendar_path}"}

    data = json.loads(calendar_path.read_text(encoding="utf-8"))
    events = data.get("evenements", [])
    kw = mot_cle.strip().lower()

    filtered = []
    for ev in events:
        if categorie and categorie != "toutes" and ev.get("categorie") != categorie:
            continue
        if semestre and semestre != "tous" and ev.get("semestre") != semestre:
            continue
        if kw and kw not in ev.get("evenement", "").lower() and kw not in ev.get("public", "").lower():
            continue
        filtered.append(ev)

    return {
        "annee_universitaire": data.get("annee_universitaire"),
        "nombre_resultats": len(filtered),
        "evenements": filtered,
    }


TOOL_REGISTRY = {
    "calcul_moyenne": calcul_moyenne,
    "calendrier_universitaire": calendrier_universitaire,
}