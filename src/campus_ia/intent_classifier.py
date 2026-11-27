import re
import json
import random
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

MODEL_NAME = "camembert-base"
EXPERIMENT_NAME = "campus-ia-intent-classification"
SEED = 42
BATCH_SIZE = 8
EPOCHS = 14
ENCODER_LR = 4e-5
HEAD_LR = 1.5e-4
MAX_LENGTH = 96


def set_seed(seed: int = SEED) -> None:
    """Fixe toutes les graines aléatoires pour garantir la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class IntentDataset(Dataset):
    """Dataset PyTorch encapsulant les questions tokenisées et leurs labels."""

    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int = MAX_LENGTH):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def load_questions(jsonl_path: Path) -> tuple[list[str], list[str]]:
    """Charge les questions et leurs intentions depuis un fichier JSONL."""
    texts, intents = [], []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            texts.append(row["question"].strip())
            intents.append(row["intention"].strip())
    return texts, intents


def evaluate_torch_model(model, dataloader: DataLoader, device: torch.device) -> tuple[list[int], list[int]]:
    """Exécute l'inférence PyTorch sur un DataLoader et retourne (y_true, y_pred)."""
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in dataloader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = torch.argmax(outputs.logits, dim=-1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
    return y_true, y_pred


def run_tfidf_baseline(
    X_train: list[str],
    y_train: list[int],
    X_val: list[str],
    y_val: list[int],
    X_test: list[str],
    y_test: list[int],
    unique_labels: list[str],
) -> dict:
    """Entraîne et évalue la baseline TF-IDF + Régression Logistique dans MLflow."""
    with mlflow.start_run(run_name="baseline_tfidf_logreg"):
        pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
            ]
        )
        pipeline.fit(X_train, y_train)

        val_pred = pipeline.predict(X_val)
        test_pred = pipeline.predict(X_test)

        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        test_f1 = f1_score(y_test, test_pred, average="macro", zero_division=0)
        test_acc = accuracy_score(y_test, test_pred)
        cm = confusion_matrix(y_test, test_pred).tolist()

        mlflow.log_params(
            {
                "model_type": "tfidf_logistic_regression",
                "ngram_range": "(1, 2)",
                "sublinear_tf": True,
                "class_weight": "balanced",
                "seed": SEED,
                "train_size": len(X_train),
                "val_size": len(X_val),
                "test_size": len(X_test),
            }
        )
        mlflow.log_metrics(
            {
                "val_f1_macro": round(val_f1, 4),
                "test_f1_macro": round(test_f1, 4),
                "test_accuracy": round(test_acc, 4),
            }
        )

        print("\n=== BASELINE : TF-IDF + RÉGRESSION LOGISTIQUE ===")
        print(f"Val F1-macro  : {val_f1:.4f}")
        print(f"Test F1-macro : {test_f1:.4f} | Test Accuracy : {test_acc:.4f}")
        print(
            classification_report(
                y_test,
                test_pred,
                target_names=unique_labels,
                digits=4,
                zero_division=0,
            )
        )

        return {
            "model_name": "TF-IDF + LogisticRegression",
            "val_f1_macro": round(val_f1, 4),
            "test_f1_macro": round(test_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "confusion_matrix": cm,
        }


def run_camembert_finetuning(
    X_train: list[str],
    y_train: list[int],
    X_val: list[str],
    y_val: list[int],
    X_test: list[str],
    y_test: list[int],
    unique_labels: list[str],
    label2id: dict[str, int],
    id2label: dict[int, str],
    model_dir: Path,
    device: torch.device,
) -> dict:
    """Fine-tune CamemBERT, journalise les courbes dans MLflow et sauvegarde le meilleur modèle."""
    n_classes = len(unique_labels)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=n_classes,
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    train_loader = DataLoader(IntentDataset(X_train, y_train, tokenizer), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(IntentDataset(X_val, y_val, tokenizer), batch_size=BATCH_SIZE)
    test_loader = DataLoader(IntentDataset(X_test, y_test, tokenizer), batch_size=BATCH_SIZE)

    optimizer_grouped_parameters = [
        {"params": model.roberta.parameters(), "lr": ENCODER_LR},
        {"params": model.classifier.parameters(), "lr": HEAD_LR},
    ]
    optimizer = AdamW(optimizer_grouped_parameters, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    class_weights = compute_class_weight(class_weight="balanced", classes=np.arange(n_classes), y=np.array(y_train))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device), label_smoothing=0.05)

    best_val_f1 = -1.0
    history = []
    model_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name="camembert_base_finetuned"):
        mlflow.log_params(
            {
                "model_name": MODEL_NAME,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "encoder_lr": ENCODER_LR,
                "head_lr": HEAD_LR,
                "max_length": MAX_LENGTH,
                "seed": SEED,
                "train_size": len(X_train),
                "val_size": len(X_val),
                "test_size": len(X_test),
            }
        )

        print("\n=== ENTRAÎNEMENT : CAMEMBERT FINE-TUNED ===")
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                batch = {k: v.to(device) for k, v in batch.items()}
                labels = batch.pop("labels")
                outputs = model(**batch)
                loss = loss_fn(outputs.logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            val_true, val_pred = evaluate_torch_model(model, val_loader, device)
            val_f1 = f1_score(val_true, val_pred, average="macro", zero_division=0)
            avg_loss = total_loss / len(train_loader)

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(avg_loss, 4),
                    "val_f1_macro": round(val_f1, 4),
                }
            )
            mlflow.log_metrics({"train_loss": avg_loss, "val_f1_macro": val_f1}, step=epoch)
            print(f"Époque {epoch:02d}/{EPOCHS:02d} | Loss={avg_loss:.4f} | Val F1-macro={val_f1:.4f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                model.save_pretrained(model_dir)
                tokenizer.save_pretrained(model_dir)

        best_model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
        test_true, test_pred = evaluate_torch_model(best_model, test_loader, device)
        test_f1_macro = f1_score(test_true, test_pred, average="macro", zero_division=0)
        test_acc = accuracy_score(test_true, test_pred)
        cm = confusion_matrix(test_true, test_pred).tolist()

        mlflow.log_metrics(
            {
                "best_val_f1_macro": round(best_val_f1, 4),
                "test_f1_macro": round(test_f1_macro, 4),
                "test_accuracy": round(test_acc, 4),
            }
        )

        print("\n=== ÉVALUATION FINALE SUR LE JEU DE TEST (CAMEMBERT) ===")
        print(f"Test F1-macro : {test_f1_macro:.4f} (Objectif Jalon 1 >= 0.80) | Accuracy : {test_acc:.4f}")
        print(
            classification_report(
                test_true,
                test_pred,
                target_names=unique_labels,
                digits=4,
                zero_division=0,
            )
        )
        print("Matrice de confusion (lignes=réel, colonnes=prédit) :")
        for label, row in zip(unique_labels, cm):
            print(f"  {label:<15} : {row}")

        return {
            "model_name": MODEL_NAME,
            "best_val_f1_macro": round(best_val_f1, 4),
            "test_f1_macro": round(test_f1_macro, 4),
            "test_accuracy": round(test_acc, 4),
            "confusion_matrix": cm,
            "learning_curves": history,
        }


def train_and_evaluate(
    data_path: Path = Path("eval/questions_ref.jsonl"),
    extra_train_path: Path = Path("data/intent_train_extra.jsonl"),
    model_dir: Path = Path("models/camembert_intent"),
    metrics_path: Path = Path("eval/intent_metrics.json"),
) -> None:
    """Compare la baseline TF-IDF et CamemBERT sur le même split stratifié avec suivi MLflow."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Périphérique d'entraînement : {device}")

    Path("mlruns").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip().lower()).replace("’", "'")

    texts, intents = load_questions(data_path)
    seen_norms = {_norm(t) for t in texts}

    if extra_train_path.exists():
        extra_texts, extra_intents = load_questions(extra_train_path)
        for t, intent in zip(extra_texts, extra_intents):
            nt = _norm(t)
            if nt not in seen_norms:
                texts.append(t)
                intents.append(intent)
                seen_norms.add(nt)

    unique_labels = sorted(set(intents))
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    y = [label2id[intent] for intent in intents]

    # Split stratifié global : 4 exemples par intention en validation (32) et 4 en test (32)
    n_classes = len(unique_labels)
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, y, test_size=n_classes * 8, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=n_classes * 4, stratify=y_temp, random_state=SEED
    )

    eval_set = {_norm(q) for q in X_val} | {_norm(q) for q in X_test}
    assert not ({_norm(q) for q in X_train} & eval_set), "Fuite de données détectée !"

    print(f"Split stratifié -> train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    baseline_results = run_tfidf_baseline(X_train, y_train, X_val, y_val, X_test, y_test, unique_labels)
    camembert_results = run_camembert_finetuning(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        unique_labels,
        label2id,
        id2label,
        model_dir,
        device,
    )

    metrics_payload = {
        "seed": SEED,
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "labels": unique_labels,
        "baseline": baseline_results,
        "camembert": camembert_results,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SYNTHÈSE COMPARATIVE (MLFLOW) ===")
    print(f"Baseline TF-IDF + LogReg : Test F1-macro = {baseline_results['test_f1_macro']:.4f}")
    print(f"CamemBERT fine-tuné      : Test F1-macro = {camembert_results['test_f1_macro']:.4f}")
    print(f"Gain CamemBERT           : {camembert_results['test_f1_macro'] - baseline_results['test_f1_macro']:+.4f}")
    print(f"Métriques exportées dans {metrics_path} et runs enregistrés dans mlruns/mlflow.db")


if __name__ == "__main__":
    train_and_evaluate()