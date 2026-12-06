# Rapport de Surveillance et de Dérive — Campus-IA (UFHB)

- **Date de génération (UTC) :** `2026-12-06T12:25:36.820168+00:00`
- **Modèle de prédiction utilisé :** `tfidf_logreg_fallback`
- **Taille référence (baseline) :** 252 questions
- **Échantillon de dérive simulé :** 20 requêtes (nouveau règlement examens + français familier/nouchi)

## 1. Indicateurs opérationnels (Journal anonymisé sans PII)

- **Requêtes journalisées :** 0
- **Latence médiane :** 0.0 ms
- **Latence P95 :** 0.0 ms
- **Taux de refus / abstention :** 0.00 %
- **Taux de blocage injection :** 0.00 %

## 2. Suivi de dérive des intentions (PSI — Population Stability Index)

- **PSI global :** `1.1894` → Statut : **`DERIVE_CRITIQUE`**
- *Rappel des seuils :* `< 0.10` stable | `0.10–0.25` dérive modérée (surveillance renforcée) | `>= 0.25` dérive critique (réentraînement / mise à jour corpus requis).

| Intention | Baseline (%) | Dérive simulée (%) | Contribution PSI |
| :--- | :---: | :---: | :---: |
| `CURSUS_LMD` | 13.10 % | 10.00 % | 0.0083 |
| `DOCUMENTS` | 11.11 % | 10.00 % | 0.0012 |
| `EXAMENS` | 13.89 % | 25.00 % | 0.0653 |
| `HORS_PERIMETRE` | 13.49 % | 10.00 % | 0.0105 |
| `INSCRIPTION` | 13.10 % | 10.00 % | 0.0083 |
| `RECLAMATION` | 11.11 % | 30.00 % | 0.1876 |
| `STAGE_MEMOIRE` | 12.30 % | 5.00 % | 0.0657 |
| `VIE_ETUDIANTE` | 11.90 % | 0.00 % | 0.8424 |

## 3. Décision & Actions déclenchées

Lorsque `PSI >= 0.25` (comme ici lors de l'apparition d'un nouveau règlement d'examens et de formulations en français familier/nouchi) :
1. Alerte automatique envoyée au responsable de maintenance.
2. Vérification et ingestion des nouveaux textes réglementaires dans `data/raw/` puis reconstruction de l'index (`retriever.py`) avec mise à jour de `chunks_sha256`.
3. Enrichissement du jeu d'intentions avec les nouveaux exemples annotés (sans PII) et réentraînement CamemBERT suivi dans MLflow.
