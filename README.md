# Campus-IA — Assistant RAG pour l'Orientation et la Scolarité (UFHB)

Assistant intelligent de questions-réponses dédié aux étudiants de l'**Université Félix Houphouët-Boigny (UFHB)**, structuré en trois jalons :

1. **Jalon 1 (`v1.0-jalon1`)** : Collecte, ingestion OCR/native, découpage sémantique calibré sur tokens réels, analyse exploratoire et classification d'intentions (`CamemBERT`).
2. **Jalon 2 (`v2.0-jalon2`)** : Moteur de recherche hybride (`BM25` + embeddings denses `multilingual-e5-small` + fusion `RRF`) évalué par `Recall@k` et `MRR`, génération citée, garde-fous et agent ReAct outillé.
3. **Jalon 3 (Industrialisation & Gouvernance)** : API `FastAPI` + interface démo, conteneur `Docker`, registre `MLflow`, surveillance/dérive (`PSI`), fiche modèle, analyse de risques (Loi 2013-450) et tests Red Team / non-régression.

---

## Structure du dépôt

```text
campus-ia-dataHard/
├── data/
│   ├── raw/                        # Documents PDF officiels (UFHB)
│   ├── processed/                  # Textes extraits (extracted_docs.jsonl) et segments (chunks.jsonl)
│   ├── index/                      # Index vectoriel local + index_manifest.json (reconstruit à la demande)
│   ├── sources.csv                 # Catalogue de provenance des documents
│   └── intent_train_extra.jsonl    # 187 exemples distincts d'entraînement d'intentions
├── docs/
│   ├── fiche_equipe.md             # Fiche de constitution d'équipe (Annexe A)
│   ├── jalon1.pdf                  # Note technique de synthèse du Jalon 1 (<= 3 pages)
│   ├── fiche_modele.md             # Model Card complète (Annexe E)
│   ├── analyse_risques.md          # Analyse de risques, loi 2013-450 et bilan Red Team
│   ├── rapport_surveillance.md     # Suivi opérationnel et PSI de dérive
│   └── journal.md                  # Journal de bord hebdomadaire du projet
├── eval/
│   ├── questions_ref.jsonl         # 65 questions de référence (dont 60 ancrées sur des chunks)
│   ├── questions_hors_corpus.jsonl # 40 questions hors-corpus réservées aux tests de refus
│   ├── intent_metrics.json         # Métriques comparatives Baseline TF-IDF vs CamemBERT (Jalon 1)
│   ├── retrieval_metrics.json      # Métriques comparatives BM25 vs Dense vs Hybride RRF (Jalon 2)
│   ├── agent_eval.json             # Benchmark 10 scénarios agent ReAct
│   ├── registry_record.json        # Empreinte du modèle enregistré dans MLflow
│   └── surveillance_metrics.json   # Métriques JSON de surveillance et PSI
├── notebooks/
│   ├── 01_eda.ipynb                # Analyse exploratoire du corpus et des questions (exécuté)
│   ├── 02_intentions.ipynb         # Courbes d'apprentissage et matrice de confusion (exécuté)
│   ├── 03_retrieval.ipynb          # Benchmark de recherche hybride et analyse d'erreurs (exécuté)
│   └── jalon2_colab_benchmark.ipynb# Benchmark QLoRA vs Few-shot vs RAG (à exécuter sur Colab GPU)
├── src/campus_ia/
│   ├── ingestion.py                # Extraction PyMuPDF + repli RapidOCR et nettoyage
│   ├── chunking.py                 # Segmentation 200-800 tokens réels CamemBERT + métadonnées
│   ├── intent_classifier.py        # Baseline TF-IDF + Fine-tuning CamemBERT + suivi MLflow
│   ├── retriever.py                # Recherche hybride BM25 + Dense + RRF + manifeste SHA-256
│   ├── generation.py               # Synthèse RAG avec citations datées et garde-fous
│   ├── tools.py                    # Outils JSON (calcul_moyenne, calendrier_universitaire)
│   ├── agent.py                    # Agent ReAct borné + journalisation des traces
│   ├── monitoring.py               # Logs anonymisés (sans PII) + PSI de dérive
│   ├── registry.py                 # Enregistrement MLflow Model Registry
│   └── api.py                      # API REST FastAPI (/health, /ask, /metrics) + interface HTML /
├── tests/                          # 17 tests pytest (retriever, chunking, generation, agent, api, non-régression, monitoring, red team)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Installation et reproduction de bout en bout

### 1. Environnement virtuel Python
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Exécution du pipeline (Jalon 1 et Jalon 2)
```powershell
# Sous Windows, désactiver le moteur Xet de Hugging Face pour stabiliser le téléchargement
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

# 1. Ingestion et OCR des documents PDF
python .\src\campus_ia\ingestion.py

# 2. Découpage sémantique en chunks [200, 800] tokens réels
python .\src\campus_ia\chunking.py

# 3. Entraînement comparatif (Baseline TF-IDF vs CamemBERT) et suivi MLflow
python .\src\campus_ia\intent_classifier.py

# 4. Construction de l'index hybride (BM25 + E5) et benchmark sur 60 questions ancrées
python .\src\campus_ia\retriever.py

# 5. Exécution des tests unitaires
$env:PYTHONPATH = "src"
python -m pytest -v
```

### 3. Visualisation des expériences et Registre MLflow (Jalon 3)
```powershell
$env:PYTHONPATH = "src"
python .\src\campus_ia\registry.py
python .\src\campus_ia\monitoring.py
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

### 4. Lancement du service FastAPI (local ou Docker)
```powershell
# En local (avec Ollama ou LM Studio lancé sur le port configuré)
$env:PYTHONPATH = "src"
$env:CAMPUS_IA_LLM_URL = "http://localhost:11434/v1"
$env:CAMPUS_IA_LLM_MODEL = "qwen2.5:3b"
uvicorn campus_ia.api:app --host 0.0.0.0 --port 8000

# Ou via Docker Compose (port 8000 + interface démo sur http://localhost:8000/)
docker compose up --build
```

---

## Résultats clés

### Jalon 1 (`v1.0-jalon1`) — Corpus & Classification d'intentions
* **Corpus** : 3 documents officiels UFHB (54 pages extraites, dont 25 pages numérisées traitées par OCR sans échec) découpés en **83 segments** conformes dans `[200, 800]` tokens réels CamemBERT (médiane : 461 tokens).
* **Classification d'intentions (Test stratifié sans fuite, $n=32$)** :
  * Baseline `TF-IDF (1-2) + Régression Logistique` : **F1-macro = 0.8437** (Accuracy = 84.38 %)
  * `CamemBERT` fine-tuné (`camembert-base`) : **F1-macro = 0.8721** (Accuracy = 87.50 %, gain de `+0.0284`)

### Jalon 2 (`v2.0-jalon2`) — Recherche hybride (`BM25 + E5 + RRF`)
Évaluation sur les **60 questions ancrées** de `eval/questions_ref.jsonl` (83 segments indexés) :

| Mode de recherche | Recall@1 | Recall@3 | Recall@5 | MRR |
| :--- | :---: | :---: | :---: | :---: |
| **BM25 (Lexical normalisé)** | `0.7167` | `0.8833` | `0.9167` | `0.8107` |
| **Dense (`intfloat/multilingual-e5-small`)** | `0.3333` | `0.6333` | `0.8333` | `0.5210` |
| **Hybride (RRF pondéré `0.60 / 0.40`, $k=20$)** | `0.5833` | `0.8667` | **`0.9500`** | `0.7372` |