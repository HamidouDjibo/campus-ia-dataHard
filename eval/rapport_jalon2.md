# Rapport d'Évaluation — Jalon 2 (RAG Hybride, Adaptation & Agent)

> **Statut :** Gabarit pré-rempli avec les mesures vérifiées du dépôt ; les sections marquées `[À COMPLÉTER]` attendent l'exécution Colab (`notebooks/jalon2_colab_benchmark.ipynb`) et l'annotation croisée humaine (`eval/annotation_croisee_30.csv`).

---

## 1. Indexation et Récupération Hybride (`eval/retrieval_metrics.json`)

Évaluation sur les **60 questions ancrées** de `eval/questions_ref.jsonl` (corpus de **83 segments**, fusion RRF `k=20`, poids `BM25 = 0.60`, `Dense = 0.40`) :

| Mode de recherche | Recall@1 | Recall@3 | Recall@5 | MRR@5 | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Lexical normalisé sans accents)** | `0.7167` | `0.8833` | `0.9167` | `0.8019` | `0.8107` |
| **Dense (`intfloat/multilingual-e5-small`)** | `0.3333` | `0.6333` | `0.8333` | `0.5053` | `0.5210` |
| **Hybride (RRF pondéré `0.60 / 0.40`, `k=20`)** | `0.5833` | `0.8667` | **`0.9500`** | `0.7314` | `0.7372` |

* **Critère d'acceptation (`Recall@5 >= 0.85`) :** **Validé (`0.9500`)**.

---

## 2. Comparaison des Stratégies d'Adaptation (`Qwen/Qwen2.5-3B-Instruct` sur Colab)

*Source attendue : exécution complète de `notebooks/jalon2_colab_benchmark.ipynb`.*

| Stratégie | Exactitude (`correct` / `partiel` / `faux`) | Taux citations vérifiables | Refus pièges hors corpus | Conclusion |
| :--- | :---: | :---: | :---: | :--- |
| **(a) LLM seul en few-shot** | `[À COMPLÉTER]` | `[À COMPLÉTER]` | `[À COMPLÉTER]` | `[À COMPLÉTER]` |
| **(b) LLM adapté par QLoRA (4-bit)** | `[À COMPLÉTER]` | `[À COMPLÉTER]` | `[À COMPLÉTER]` | `[À COMPLÉTER]` |
| **(c) Pipeline RAG hybride** | `[À COMPLÉTER]` | `[À COMPLÉTER]` | `[À COMPLÉTER]` | `[À COMPLÉTER]` |

---

## 3. Évaluation de la Génération & Annotation Croisée (30 réponses)

* **Taux de citations vérifiables (`eval/run_jalon2_eval.py --mode full`) :** `[À COMPLÉTER]` (cible `>= 90 %`).
* **Taux d'abstention sur ≥ 15 pièges hors corpus (`eval/questions_hors_corpus.jsonl`) :** `[À COMPLÉTER]` (cible `>= 80 %`).
* **Annotation manuelle croisée (2 membres, `eval/compute_iaa.py`) :**
  * Nombre de réponses annotées : `30` `[À COMPLÉTER]`
  * Accord brut (`raw_agreement`) : `[À COMPLÉTER]`
  * Kappa de Cohen (`cohen_kappa`) : `[À COMPLÉTER]`

---

## 4. Agent ReAct Outillé (`eval/agent_eval.json`)

* **Outils implémentés (`src/campus_ia/tools.py`) :** `calcul_moyenne` et `calendrier_universitaire` (`data/calendrier_universitaire.json`).
* **Résultat mesuré initial (`hermes-3-llama-3.2-3b`) :** **7 / 10** scénarios réussis (`AG-01` à `AG-08` réussis ; `AG-09` et `AG-10` en échec avant correctif).
* **Correctifs appliqués :** prise en charge des semestres composés `S1-S2` dans `tools.py` et guidage explicite rattrapage/soutenance dans `agent.py`.
* **Revalidation cible (`evaluate_agent_on_10_queries`) :** `[À COMPLÉTER — objectif 10/10]`.
