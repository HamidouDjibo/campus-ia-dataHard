# 📋 Fiche de Constitution d'Équipe (Annexe A)

> **Projet Fil Rouge : « Campus-IA UFHB »**  
> **Master 2 Data Science & Intelligence Artificielle (Promotion 2026-2027)**  
> **Université Félix Houphouët-Boigny — UFR Mathématiques et Informatique**  
> **Enseignant responsable :** Dr Beman Hamidja KAMAGATE (`beman2017@gmail.com`)

---

## Informations Générales de l'Équipe

| Rubrique | Renseignement de l'Équipe |
| :--- | :--- |
| **Nom de l'équipe** | `dataHard` |
| **Coordonnateur(trice)** | Hamidou Djibo (`djibo8526@gmail.com`) |
| **Membre 2** | [Nom & Prénoms à compléter] — Rôle : Modèles & NLP (CamemBERT, QLoRA, MLflow) |
| **Membre 3** | [Nom & Prénoms à compléter] — Rôle : RAG & Agent (Indexation dense/BM25, ReAct) |
| **Membre 4** | [Nom & Prénoms à compléter] — Rôle : MLOps & Gouvernance (FastAPI, Docker, Risques) |
| **URL du dépôt Git privé** | `https://github.com/HamidouDjibo/campus-ia-dataHard` |
| **Enseignant invité sur Git** | Oui (`beman2017@gmail.com`) |

---

## Périmètre Fonctionnel et Domaines Retenus (au moins 5)

Conformément à la section 3.3 du cahier des charges, notre solution Campus-IA couvre les domaines suivants :

1. **Inscriptions et réinscriptions :** Procédures bacheliers, pièces justificatives, conditions d'âge et filières d'accès en Licence.
2. **Organisation des études LMD :** Semestres, UE, crédits d'enseignement, offres de formation des différentes UFR.
3. **Examens et évaluations :** Sessions normales et rattrapages, modalités de contrôle (corpus + tests d'abstention si circulaire absente).
4. **Réclamations et délibérations :** Procédures de réclamation de notes, délais de recours, contrôle administratif.
5. **Stages et mémoires :** Conventions de stage, SSIP, entrepreneuriat étudiant (PEE) et soutenances.
6. **Délivrance de documents :** Attestations, relevés de notes officiels et diplômes.
7. **Vie étudiante & Gouvernance :** Bourses, services du CROU-A1, organisation institutionnelle (Décret n° 2023-613).

---

## Ressources de Calcul Mobilisées
- **Environnement de développement local :** CPU multi-cœur pour les tests, API FastAPI, conteneurisation Docker et LLM local quantifié.
- **Ressources GPU :** Google Colab (GPU T4) pour le fine-tuning CamemBERT et le benchmark QLoRA 4-bit (`Qwen/Qwen2.5-3B-Instruct`).
- **Moteur LLM cible :** Modèle ouvert quantifié (1B à 8B paramètres) servi localement via Ollama / LM Studio / llama.cpp.
