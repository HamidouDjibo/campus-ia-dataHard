# Journal de bord du projet Campus-IA (UFHB)

## Jalon 1 — Corpus, Ingestion, EDA et Classification d'Intentions (`v1.0-jalon1`)

### Semaine 1 — Cadrage, collecte documentaire et ingestion OCR
- **Contributeur** : DJIBO Hamidou
- **Actions réalisées** :
  - Structuration complète du dépôt (`src/campus_ia/`, `data/`, `eval/`, `notebooks/`, `docs/`, `tests/`).
  - Collecte de 3 sources institutionnelles officielles de l'UFHB (54 pages) et documentation de provenance dans `data/sources.csv`.
  - Implémentation de `src/campus_ia/ingestion.py` combinant extraction native `PyMuPDF` (29 pages) et repli `RapidOCR ONNX Runtime` sur les 25 pages scannées du décret n° 2023-613 (0 page en échec).
- **Difficultés & décisions** :
  - *Disponibilité documentaire* : Les règlements intérieurs d'examens et maquettes par UE n'étant pas publiés en PDF téléchargeable sur le portail web public de l'UFHB, seuls les textes officiels vérifiables ont été retenus. Les 40 questions portant sur des circulaires non publiées sont isolées dans `eval/questions_hors_corpus.jsonl` pour tester le refus de réponse au Jalon 3.

### Semaine 2 — Segmentation sur tokens réels, EDA et jeu de 252 questions
- **Contributeur** : DJIBO Hamidou
- **Actions réalisées** :
  - Recalibration de `src/campus_ia/chunking.py` sur le tokenizer réel de `camembert-base` : **83/83 segments** conformes dans `[200, 800]` tokens réels (min : 205, médiane : 461, max : 681), avec traçabilité `page_start` / `page_end` et métadonnée `domaine` (Annexe C).
  - Constitution de **252 questions distinctes** réparties sur 8 intentions (`65` dans `eval/questions_ref.jsonl` dont **60 ancrées** sur des `chunk_id` vérifiés, et `187` exemples distincts dans `data/intent_train_extra.jsonl`).
  - Correction et exécution de `notebooks/01_eda.ipynb` (aplatissement des 54 pages réelles, audit OCR, tokens réels et domaines).
- **Difficultés & décisions** :
  - *Calibration des tokens* : L'estimation lexicale (`1.35 * mots`) sous-estimait la longueur réelle des tableaux Markdown et articles juridiques. Passage au comptage exact via `AutoTokenizer("camembert-base")` pour garantir la conformité `[200, 800]`.

### Semaine 3 — Classification d'intentions, suivi MLflow et clôture (`v1.0-jalon1`)
- **Contributeur** : DJIBO Hamidou
- **Actions réalisées** :
  - Comparaison dans `src/campus_ia/intent_classifier.py` entre `TF-IDF (1-2) + Régression Logistique` (**F1-macro = 0.8437**) et `camembert-base` fine-tuné avec pondération équilibrée des classes et label smoothing (**F1-macro = 0.8721**, Accuracy = **87.50 %**) sur un split stratifié sans fuite (`188 train / 32 val / 32 test`), journalisé dans `MLflow` (`sqlite:///mlruns/mlflow.db`).
  - Exécution de `notebooks/02_intentions.ipynb`, rédaction de la note de synthèse `docs/jalon1.pdf` ($\le 3$ pages), mise à jour du `README.md` et création du tag Git `v1.0-jalon1`.

---

## Jalon 2 — Moteur de Recherche Hybride (`v2.0-jalon2`)

### Semaine 4 — Indexation BM25 + Dense, fusion RRF et analyse d'erreurs
- **Contributeur** : DJIBO Hamidou
- **Actions réalisées** :
  - Implémentation de `src/campus_ia/retriever.py` combinant `BM25Okapi` (normalisation sans accents et filtrage des mots vides), `intfloat/multilingual-e5-small` (384 dimensions, persistance dans `data/index/`) et fusion de rangs pondérée `RRF` (`k=20`, poids `0.6/0.4`).
  - Évaluation sur les **60 questions ancrées** de `eval/questions_ref.jsonl` avec suivi `MLflow` (`campus-ia-retrieval`) et export dans `eval/retrieval_metrics.json` (**Hybride : Recall@3 = 0.8667, Recall@5 = 0.9500, MRR = 0.7372**).
  - Exécution de `notebooks/03_retrieval.ipynb`, ajout des tests unitaires `tests/test_retriever.py`, rédaction de `docs/jalon2.pdf` et création du tag Git `v2.0-jalon2`.
- **Difficultés & décisions** :
  - *Biais OCR, constantes RRF et diagnostic du rang 27 (`Q098`)* : La première passe (`k=60`, BM25 brut) plafonnait à `0.7167` en Recall@3. La suppression des diacritiques dans BM25 et le calibrage RRF (`k=20`, poids `0.60/0.40`) ont hissé le `Recall@5` hybride à `0.9500` (57/60 questions). Sur les 8 requêtes hors top-3, 7 se situent entre les rangs 4 et 7 (`Q055`, `Q064`, `Q065`, `Q069`, `Q084`, `Q090`, `Q099`) et 1 cas isolé (`Q098`, attributions du Président de l'UFHB) apparaît au rang 27 en raison de la dilution IDF des termes administratifs génériques dans les visas du décret n° 2023-613.
  - *Reproductibilité et efficacité* : Ajout du chargement paresseux de l'encodeur dense (le mode `bm25` n'exécute plus E5), d'un manifeste `data/index/index_manifest.json` avec empreinte SHA-256 de `chunks.jsonl` et de 6 tests unitaires dans `tests/test_retriever.py`.
