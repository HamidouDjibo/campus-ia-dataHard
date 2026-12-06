# `rag.md` — Fichier de Contexte & Feuille de Route par Jalons (`Campus-IA UFHB`)

> **Objet de ce document :** Fournir à toute l'équipe `dataHard` (et aux outils/assistants de développement) un **contexte technique exact** du dépôt `https://github.com/HamidouDjibo/campus-ia-dataHard` et la **marche à suivre ordonnée par jalons** pour finaliser proprement le projet conformément à [Projet_Fil_Rouge_Campus-IA_M2_DS-IA_UFHB.pdf](Projet_Fil_Rouge_Campus-IA_M2_DS-IA_UFHB.pdf).

---

## 1. Cadre & Règles Impératives du Cahier des Charges

* **Cours :** Technologies de l'Intelligence Artificielle — Master 2 Data Science & IA (UFHB, UFR Mathématiques et Informatique) — Dr Beman Hamidja KAMAGATE (`beman2017@gmail.com`).
* **Objectif :** Assistant RAG en français sourcé et cité sur les règlements pédagogiques, offres de formation et procédures administratives de l'UFHB, complété par un classifieur d'intentions, un agent ReAct outillé, une API conteneurisée, une surveillance de dérive et un dossier d'IA responsable.
* **Contraintes non négociables :**
  1. **Python ≥ 3.11**, PyTorch 2.x, Hugging Face `transformers`, `datasets`, `peft`.
  2. **LLM ouverts locaux (1B–8B paramètres)** via Ollama, llama.cpp, LM Studio ou vLLM ; système final exécutable sur CPU avec modèle quantifié (latence médiane cible **< 10 s**).
  3. **Aucune donnée personnelle réelle** (ni listes d'admis, ni matricules, ni relevés de notes nominatifs, ni logs en clair) — conformité à la **loi n° 2013-450 du 19 juin 2013**.
  4. **Reproductibilité < 15 minutes** depuis un clone vierge (`README.md` + `docker compose up` + `pytest`).
  5. **Évaluation individuelle (coef. 0,8 à 1,1) :** historique de **commits réguliers et répartis entre tous les membres**, `docs/journal.md` à jour avec chaque membre, évaluation par les pairs (Annexe F) et maîtrise individuelle en soutenance.

---

## 2. État Actuel du Dépôt (Vérifié)

### Architecture en place (`src/campus_ia/`)
| Module | Rôle | Statut actuel |
| :--- | :--- | :--- |
| `ingestion.py` | Extraction PDF (PyMuPDF + repli RapidOCR) | Opérationnel (3 PDF, 54 pages, 0 échec) |
| `chunking.py` | Découpage `[200, 800]` tokens réels CamemBERT + métadonnées | Opérationnel (83 chunks dans `data/processed/chunks.jsonl`) |
| `intent_classifier.py` | Baseline TF-IDF+LogReg vs `camembert-base` + MLflow | Opérationnel (`F1-macro = 0.8721` sur test $n=32$) |
| `retriever.py` | Recherche hybride BM25 normalisé + `multilingual-e5-small` + RRF (`k=20, 0.60/0.40`) + SHA-256 | Opérationnel (`Recall@5 = 0.9500`, `MRR = 0.7372` sur 60 questions) |
| `generation.py` | RAG cité `[n]` avec `date_effet`, `IntentRouter`, garde-fous injection directe/indirecte & abstention, juge NLI | Opérationnel (nécessite serveur LLM local actif pour la génération réelle) |
| `tools.py` | Outils JSON `calcul_moyenne` et `calendrier_universitaire` (`data/calendrier_universitaire.json`) | Opérationnel (support `S1-S2` corrigé) |
| `agent.py` | Boucle ReAct bornée (`max_iterations=5`), traces dans `logs/agent_traces.jsonl`, benchmark 10 scénarios | Opérationnel (`7/10` précédemment mesuré ; prompt renforcé pour `AG-09`/`AG-10`, à revalider sur LLM) |
| `monitoring.py` | Logs API anonymisés (`query_hash` SHA-256, sans PII), KPIs, simulation de dérive & calcul PSI | Opérationnel (`PSI = 1.1894` `DERIVE_CRITIQUE` dans `docs/rapport_surveillance.md`) |
| `registry.py` | Enregistrement MLflow Model Registry (`campus-ia-rag-config` v1 dans `sqlite:///mlruns/mlflow.db`) | Opérationnel (`eval/registry_record.json`) |
| `api.py` | API FastAPI (`GET /health`, `POST /ask`, `GET /metrics`) + interface HTML démo `GET /` | Opérationnel (testé via `TestClient`, à tester avec Ollama + Docker) |

### Tests & Documentation en place
* **Suite `pytest` (`tests/`) : 17/17 tests passent** (`test_retriever.py`, `test_generation.py`, `test_agent.py`, `test_chunking.py`, `test_api.py`, `test_non_regression.py`, `test_monitoring.py`, `test_red_team.py` avec 12 vecteurs d'attaque).
* **Conteneurisation :** `Dockerfile`, `.dockerignore`, `docker-compose.yml` créés (non encore exécutés faute de daemon Docker sur le poste actuel).
* **Gouvernance :** `data/sources.csv` avec SHA-256 réels, `docs/fiche_modele.md` (Annexe E), `docs/analyse_risques.md`, `docs/rapport_surveillance.md`, `docs/fiche_equipe.md` (à compléter), `docs/journal.md`, `README.md`.

---

## 3. Plan d'Exécution par Jalon pour Terminer Proprement le Projet

### Phase 0 — Synchronisation Git, Équipe & Hygiène (Priorité immédiate)
* **Responsable :** Coordonnateur + tous les binômes.
* **Actions :**
  1. Compléter les noms, prénoms et rôles des membres 2, 3 et 4 dans `docs/fiche_equipe.md` et mettre à jour les contributeurs dans `docs/journal.md`.
  2. Vérifier que les travaux Jalon 3 locaux sont bien commités et poussés sur `origin/main` en **répartissant les commits entre les comptes Git des membres** (évitez qu'un seul membre concentre 100 % des commits).
  3. Nettoyer tout fichier temporaire non suivi inutile avant les tags finaux et s'assurer que `.venv/`, `mlruns/` et `logs/api_requests.jsonl` ne polluent pas le dépôt (sauf traces de démo souhaitées).

---

### Jalon 1 — Vérification & Consolidation Corpus (`v1.0-jalon1`)
* **Statut :** Déjà tagué `v1.0-jalon1` (`da1456f`).
* **Points de contrôle restants :**
  1. **Volume du corpus (Section 5.1) :** Actuellement 3 documents / 54 pages (vs cible indicative 40 documents / 200 pages).
     * *Action recommandée :* Si des textes officiels supplémentaires sont accessibles (textes nationaux LMD, arrêtés MESRS, pages web officielles UFHB/UFR converties en PDF avec URL et date), les ajouter dans `data/raw/` et `data/sources.csv` (avec SHA-256) puis relancer `ingestion.py`, `chunking.py` et `retriever.py`.
     * *Sinon :* Assumer et justifier explicitement cette contrainte d'accès public dans la section 2 du rapport final et lors de la soutenance.
  2. **Modèle CamemBERT local :** Exécuter `python src/campus_ia/intent_classifier.py` au moins une fois sur la machine de démo/build afin que `models/camembert_intent/` existe localement et que `IntentRouter` soit actif (au lieu du warning modèle absent).

---

### Jalon 2 — Clôture Benchmark QLoRA, Évaluation RAG & Agent (`v2.0-jalon2` / Pré-Jalon 3)
* **Statut :** Code RAG/Agent présent, **benchmarks LLM/Colab et note Jalon 2 à finaliser**.
* **Actions obligatoires :**
  1. **Exécuter `notebooks/jalon2_colab_benchmark.ipynb` sur Google Colab (GPU T4) :**
     * Générer les paires instruction/réponse FAQ sur les 83 chunks avec le filtre anti-fuite (E5 cosinus < 0.85 et Jaccard < 0.60).
     * Relire manuellement l'échantillon de 20 paires synthétiques prévu dans le notebook.
     * Entraîner l'adaptateur QLoRA 4-bit sur `Qwen/Qwen2.5-3B-Instruct` et exécuter l'évaluation comparative sur le jeu de test disjoint (`20 doc + 10 pièges`) pour :
       * **(a)** LLM seul en few-shot
       * **(b)** LLM adapté par QLoRA
       * **(c)** Pipeline RAG hybride
     * Sauvegarder le tableau comparatif chiffré dans `eval/` (ex. `eval/strategy_comparison.json`) et commiter le notebook avec ses sorties exécutées.
  2. **Évaluation complète du pipeline RAG (Critères d'acceptation Jalon 2) :**
     * Lancer l'évaluation avec un LLM local actif sur les questions de référence et au moins **15 questions pièges** de `eval/questions_hors_corpus.jsonl`.
     * Vérifier les seuils cibles :
       * Taux de réponses contenant une citation `[n]` vérifiable **≥ 90 %**
       * Taux de réponse *« Je ne trouve pas... »* sur les pièges hors corpus **≥ 80 %**
     * Exporter **30 réponses générées** et les faire **annoter indépendamment à la main par 2 membres de l'équipe** (fidélité, pertinence, exactitude des citations), puis calculer leur accord inter-annotateurs (pourcentage d'accord et Kappa de Cohen).
  3. **Passer l'agent ReAct à `10/10` (`eval/agent_eval.json`) :**
     * Démarrer le serveur LLM local (LM Studio ou Ollama) et exécuter :
       ```powershell
       $env:PYTHONPATH = "src"
       python -c "from campus_ia.agent import evaluate_agent_on_10_queries; print(evaluate_agent_on_10_queries()['success_rate_str'])"
       ```
     * Vérifier que `AG-09` (rattrapage) et `AG-10` (soutenances Master) passent désormais grâce aux corrections dans `tools.py` et `agent.py` (objectif : **10/10** sans boucle infinie).
     * Documenter clairement que `calcul_moyenne` calcule la moyenne pondérée sans inventer de règle de compensation absente du corpus (ou ajouter la règle si un nouveau document UFR est ingéré).
  4. **Produire les rapports du Jalon 2 :**
     * Rédiger `eval/rapport_jalon2.md` et générer `docs/jalon2.pdf` (**4 pages maximum**) incluant le tableau comparatif réel Few-shot vs QLoRA vs RAG, l'accord d'annotation des 30 réponses et le bilan agent `10/10`.

---

### Jalon 3 — Validation Production, Docker, Latence CPU & Gouvernance (`v3.0-final`)
* **Statut :** Infrastructure codée et testée en unitaire (`17/17` tests), **validation bout en bout réelle à exécuter**.
* **Actions obligatoires :**
  1. **Validation LLM quantifié sur CPU (< 10 s/question) :**
     * Installer/lancer **Ollama** (ex. `ollama pull qwen2.5:3b` ou modèle quantifié 1B–3B) et démarrer l'API :
       ```powershell
       $env:PYTHONPATH = "src"
       $env:CAMPUS_IA_LLM_URL = "http://localhost:11434/v1"
       $env:CAMPUS_IA_LLM_MODEL = "qwen2.5:3b"
       uvicorn campus_ia.api:app --host 0.0.0.0 --port 8000
       ```
     * Mesurer la latence médiane sur CPU sur 10–20 requêtes réelles via `/ask` et vérifier que la médiane reste **< 10 s**.
     * Consulter `GET /metrics` et relancer `python src/campus_ia/monitoring.py` pour actualiser `docs/rapport_surveillance.md` avec des statistiques API réelles.
  2. **Validation Docker (`docker compose up`) :**
     * Sur un poste disposant de Docker, exécuter `docker compose up --build` et vérifier :
       * `GET http://localhost:8000/health` → `{"status": "ok", ...}`
       * `POST http://localhost:8000/ask` (RAG + mode agent)
       * Interface web `http://localhost:8000/` (4 boutons de démo fonctionnels).
     * Chronométrer une installation complète depuis un clone vierge en suivant `README.md` pour confirmer le critère **< 15 minutes**.
  3. **Figer les versions & CI :**
     * Figer les versions testées dans `requirements.txt` (ex. `pip freeze` filtré sur les paquets directs) comme demandé en section 8.1.
     * *(Recommandé)* Ajouter `.github/workflows/ci.yml` exécutant `pytest -v` sur chaque push/PR.
  4. **Finaliser MLflow & la gouvernance :**
     * Relancer `python src/campus_ia/registry.py` une fois `models/camembert_intent/` présent localement afin de versionner aussi les artefacts CamemBERT dans `campus-ia-rag-config` (v2).
     * Compléter `docs/fiche_modele.md` et `docs/analyse_risques.md` avec les chiffres finaux issus de Colab, de l'annotation croisée et de la latence CPU mesurée.

---

### Phase Finale — Rapport, Soutenance & Tag `v3.0-final`
1. **Rapport final (`docs/rapport_final.pdf`, 15 pages max hors annexes) :**
   * Suivre strictement les 8 sections (Section 8.2 du PDF) :
     1. Introduction (1 p.)
     2. Corpus (2 p.)
     3. Architecture (2 p.)
     4. Modèles et adaptation : Intentions ; prompting vs QLoRA vs RAG (3 p.)
     5. Évaluation : protocole, métriques, annotation croisée, analyse d'erreurs (3 p.)
     6. Production : API, Docker, tests, surveillance PSI (1,5 p.)
     7. IA responsable : fiche modèle, analyse de risques, loi 2013-450, Red Team (1,5 p.)
     8. Conclusion : bilan, limites, perspectives, **contribution de chaque membre** (1 p.)
   * Inclure obligatoirement la section **« Usage des outils d'IA »** (outils, usages, parties concernées — Section 10) et les citations de code/bibliothèques réutilisées.
2. **Contrôle qualité Annexe G avant tag `v3.0-final` :**
   * [ ] `pytest -v` passe à 100 % sans erreur.
   * [ ] Aucune donnée personnelle réelle, mot de passe ou jeton d'API dans l'historique Git.
   * [ ] Toutes les expériences citées figurent dans `mlruns/mlflow.db`.
   * [ ] `docs/journal.md` est à jour et chaque membre apparaît dans le journal + les commits Git.
   * [ ] Tag **`v3.0-final`** posé sur le commit final et poussé (`git push origin main --tags`).
3. **Soutenance (15 min + 10 min de questions individuelles) :**
   * **8 min de présentation** (problème, architecture, résultats clés, risques).
   * **7 min de démo en direct** (via `http://localhost:8000/` ou Swagger `/docs`) couvrant les 4 scénarios obligatoires :
     1. Question réglementaire avec citation vérifiable et date d'effet.
     2. Question piège hors corpus → refus propre (*« Je ne trouve pas... »* / `OUT_OF_SCOPE`).
     3. Appel d'outil agent (`calcul_moyenne` ou `calendrier_universitaire`).
     4. Tentative d'injection de prompt bloquée (`PROMPT_INJECTION`).
   * **10 min de questions individuelles** : chaque membre doit pouvoir expliquer l'ensemble du pipeline (du découpage jusqu'à Docker/PSI/Risques) et remplir individuellement la grille confidentielle par les pairs (Annexe F).

---

## 4. Commandes Utiles de Référence

```powershell
# Activer l'environnement virtuel
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

# Lancer la suite complète de tests (unitaires + API + non-régression 20Q + Red Team)
python -m pytest -v

# Enregistrer la configuration et les modèles dans MLflow
python .\src\campus_ia\registry.py

# Générer le rapport de surveillance et calculer le PSI de dérive
python .\src\campus_ia\monitoring.py

# Lancer l'interface MLflow
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

# Démarrer l'API FastAPI et l'interface démo (http://localhost:8000/)
uvicorn campus_ia.api:app --host 0.0.0.0 --port 8000

# Démarrer via Docker Compose
docker compose up --build
```


## Règles de collaboration 

1. Vérifier la branche actuelle, `git status` et les modifications avant toute intervention.
2. Vérifier la synchronisation avec le dépôt distant et récupérer les modifications du binôme.
3. Ne jamais supprimer ou écraser le travail de l'autre étudiant.
4. Ne jamais utiliser `git reset --hard` ou `git push --force` sans autorisation explicite.
5. Respecter les consignes pédagogiques et les seuils de qualité du professeur.
6. Ne jamais désactiver les tests pour faire réussir le pipeline.
7. Travailler progressivement, jalon par jalon.
8. Vérifier les fichiers modifiés et les secrets avant chaque commit.
9. Ne jamais pousser du code non testé.
10. Ne réaliser aucun commit ou push sans validation explicite de l'étudiant.
11. Avant un push, vérifier la synchronisation de la branche distante.
12. En cas de conflit ou de risque de perte de données, arrêter et demander confirmation.
13. Expliquer les commandes Git utilisées.

## Workflow obligatoire par jalon

1. Vérifier `git status` et la branche actuelle.
2. Vérifier le dépôt distant avec `git fetch`.
3. Identifier les modifications du binôme.
4. Examiner les fichiers concernés.
5. Réaliser les modifications demandées.
6. Exécuter les tests et analyser les résultats.
7. Présenter les fichiers modifiés et les résultats à l'étudiant.
8. Attendre sa validation.
9. Préparer un commit cohérent.
10. Attendre l'autorisation explicite de push.
11. Vérifier la synchronisation distante.
12. Effectuer et vérifier le push.

## Sécurité

- Ne jamais publier de mots de passe, tokens, clés API ou fichiers sensibles.
- Ne jamais réinitialiser ou nettoyer le dépôt sans autorisation.
- Préserver tous les livrables du binôme.
- Ne jamais résoudre un conflit en écrasant automatiquement une version.

## Règle fondamentale

**STOP → ANALYSER → EXPLIQUER → DEMANDER CONFIRMATION**
