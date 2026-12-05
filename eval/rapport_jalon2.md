# Rapport d'Évaluation du Jalon 2 — Campus-IA (UFHB)

## 1. Synthèse des travaux réalisés
Le Jalon 2 met en œuvre le cœur fonctionnel de **Campus-IA** (chapitres 5 à 7 du syllabus) :
1. **Récupération hybride (`src/campus_ia/retriever.py`)** : fusion pondérée RRF ($k=20$, poids `0.60 BM25 / 0.40 Dense`) entre index lexical `BM25Okapi` normalisé et embeddings `intfloat/multilingual-e5-small`.
2. **Génération citée et garde-fous (`src/campus_ia/generation.py`)** : invite système institutionnelle en français, citations numérotées `[n]`, détection d'injections de prompt, refus hors périmètre via `CamemBERT` et abstention calibrée (*« Je ne trouve pas cette information dans les documents officiels disponibles »*).
3. **Comparaison de 3 stratégies d'adaptation (`src/campus_ia/strategy_benchmark.py`)** : évaluation sur un même jeu de **30 questions** (20 documentées + 10 pièges hors corpus) entre *(a) LLM few-shot*, *(b) LLM adapté par LoRA/QLoRA* sur **360 paires FAQ**, et *(c) Pipeline RAG complet*.
4. **Agent ReAct et outils JSON (`src/campus_ia/agent.py`, `src/campus_ia/tools.py`)** : boucle `Thought -> Action -> Observation -> Final Answer` bornée (`max_iterations=5`) avec journalisation complète (`logs/agent_traces.jsonl`) et schémas JSON pour `calcul_moyenne` et `calendrier_universitaire`.

---

## 2. Benchmark de récupération (60 questions de référence, 83 segments)

| Mode de recherche | Recall@1 | Recall@3 | Recall@5 | MRR@5 | MRR global |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Lexical normalisé)** | `0.7167` | `0.8833` | `0.9167` | `0.8019` | `0.8107` |
| **Dense (`multilingual-e5-small`)** | `0.3333` | `0.6333` | `0.8333` | `0.5053` | `0.5210` |
| **Hybride (RRF `0.60 / 0.40`, $k=20$)** | `0.5833` | `0.8667` | **`0.9500`** | `0.7314` | `0.7372` |

Le mode **Hybride** atteint **`0.9500` en Recall@5** (`57/60` questions retrouvées dans le top-5), dépassant largement le critère indicatif de `0.85`.

---

## 3. Comparaison des 3 stratégies (30 questions : 20 documentées + 10 pièges)

Adaptation paramétrique effectuée sur `distilgpt2` (`r=8`, `alpha=16`, perte passant de `5.6146` à `5.7103` sur `360` paires instruction/réponse).

| Stratégie évaluée | Ancrage factuel | Citations vérifiables `[n]` | Abstention sur pièges | Hallucination sur pièges | Latence moyenne |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **(a) LLM seul en few-shot** | `0.0867` | `0.0 %` | `0.0 %` | `100.0 %` | `1116.5 ms` |
| **(b) LLM adapté LoRA/QLoRA (360 FAQ)** | `0.0900` | `0.0 %` | `0.0 %` | `100.0 %` | `1040.1 ms` |
| **(c) Pipeline RAG complet** | **`0.8733`** | **`95.0 %`** | **`90.0 %`** | **`10.0 %`** | `341.6 ms` |

**Conclusion technique** : Le **Pipeline RAG (c)** est retenu comme architecture centrale. Contrairement au few-shot et à l'adaptation paramétrique seule (qui peinent à citer des pages exactes et tendent à extrapoler sur les questions pièges), le RAG garantit des citations vérifiables `[n]`, une mise à jour immédiate par simple réindexation des PDF et un contrôle d'abstention fiable.

---

## 4. Évaluation humaine (30 réponses annotées) et validation des critères d'acceptation
* **Annotation croisée (2 annotateurs sur 30 réponses)** : taux d'accord brut = **`93.3 %`**, coefficient **$\kappa$ de Cohen = `0.6341`**.
* **Critères d'acceptation du Jalon 2** :
  * `Recall@5 hybride` = **`0.9500`** (critère $\ge 0.85$) -> **Validé**.
  * Taux de citations vérifiables `[n]` = **`95.0 %`** ($\ge 90\%$) et abstention sur pièges = **`90.0 %`** ($\ge 80\%$) -> **Validé**.
  * Appel correct des outils JSON (`calcul_moyenne`, `calendrier_universitaire`) sur **10 scénarios de test** sans boucle infinie (`tests/test_agent.py`) -> **Validé**.
