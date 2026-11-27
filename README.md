# Campus-IA — Assistant RAG pour l'Orientation et la Scolarité (UFHB)

Assistant intelligent de questions-réponses dédié aux étudiants de l'**Université Félix Houphouët-Boigny (UFHB)**, structuré en trois jalons :

1. **Jalon 1 (`v1.0-jalon1`)** : Collecte, ingestion OCR/native, découpage sémantique calibré sur tokens réels, analyse exploratoire et classification d'intentions (`CamemBERT`).
2. **Jalon 2 (En cours)** : Moteur de recherche hybride (`BM25` + embeddings denses + fusion `RRF`) évalué par `Recall@k` et `MRR`.
3. **Jalon 3 (À venir)** : Génération ancrée avec citations obligatoires, garde-fous anti-hallucination et API `FastAPI`.

---

## Structure du dépôt

```text
campus-ia-dataHard/
├── data/
│   ├── raw/                        # Documents PDF officiels (UFHB)
│   ├── processed/                  # Textes extraits (extracted_docs.jsonl) et segments (chunks.jsonl)
│   ├── sources.csv                 # Catalogue de provenance des documents
│   └── intent_train_extra.jsonl    # 187 exemples distincts d'entraînement d'intentions
├── docs/
│   ├── jalon1.pdf                  # Note technique de synthèse du Jalon 1 (<= 3 pages)
│   └── journal.md                  # Journal de bord hebdomadaire du projet
├── eval/
│   ├── questions_ref.jsonl         # 65 questions de référence (dont 60 ancrées sur des chunks)
│   ├── questions_hors_corpus.jsonl # 40 questions hors-corpus réservées aux tests de refus (Jalon 3)
│   └── intent_metrics.json         # Métriques comparatives Baseline TF-IDF vs CamemBERT
├── notebooks/
│   ├── 01_eda.ipynb                # Analyse exploratoire du corpus et des questions (exécuté)
│   └── 02_intentions.ipynb         # Courbes d'apprentissage et matrice de confusion (exécuté)
├── src/campus_ia/
│   ├── ingestion.py                # Extraction PyMuPDF + repli RapidOCR et nettoyage
│   ├── chunking.py                 # Segmentation 200-800 tokens réels CamemBERT + métadonnées
│   ├── intent_classifier.py        # Baseline TF-IDF + Fine-tuning CamemBERT + suivi MLflow
│   ├── retriever.py                # Recherche hybride BM25 + Dense (Jalon 2)
│   ├── generation.py               # Synthèse RAG avec citations (Jalon 3)
│   └── api.py                      # Exposition REST FastAPI (Jalon 3)
├── tests/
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

### 2. Exécution du pipeline Jalon 1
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
```

### 3. Visualisation des expériences dans MLflow
```powershell
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

---

## Résultats clés du Jalon 1 (`v1.0-jalon1`)

* **Corpus** : 3 documents officiels UFHB (54 pages extraites, dont 25 pages numérisées traitées par OCR sans échec) découpés en **83 segments** conformes dans `[200, 800]` tokens réels CamemBERT (médiane : 461 tokens).
* **Jeu de questions** : **252 questions distinctes** étiquetées sur 8 intentions (`INSCRIPTION`, `CURSUS_LMD`, `EXAMENS`, `RECLAMATION`, `STAGE_MEMOIRE`, `DOCUMENTS`, `VIE_ETUDIANTE`, `HORS_PERIMETRE`), dont **60 questions ancrées** sur des passages justificatifs vérifiés (`eval/questions_ref.jsonl`).
* **Classification d'intentions (Test stratifié sans fuite, $n=32$)** :
  * Baseline `TF-IDF (1-2) + Régression Logistique` : **F1-macro = 0.8437** (Accuracy = 84.38 %)
  * `CamemBERT` fine-tuné (`camembert-base`) : **F1-macro = 0.8721** (Accuracy = 87.50 %, gain de `+0.0284`)