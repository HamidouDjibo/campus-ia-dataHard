import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

MODEL_NAME = "camembert-base"
SEED = 42
BATCH_SIZE = 8
EPOCHS = 12
ENCODER_LR = 5e-5
HEAD_LR = 3e-4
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


def evaluate_model(model, dataloader: DataLoader, device: torch.device) -> tuple[list[int], list[int]]:
    """Exécute l'inférence sur un DataLoader et retourne (y_true, y_pred)."""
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


def train_and_evaluate(
    data_path: Path = Path("eval/questions_ref.jsonl"),
    extra_train_path: Path = Path("data/intent_train_extra.jsonl"),
    model_dir: Path = Path("models/camembert_intent"),
    metrics_path: Path = Path("eval/intent_metrics.json"),
) -> None:
    """Entraîne CamemBERT sans fuite de données et sauvegarde le meilleur checkpoint."""
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Périphérique d'entraînement : {device}")

    texts, intents = load_questions(data_path)
    unique_labels = sorted(set(intents))
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    y = [label2id[intent] for intent in intents]

    # 1. Découpage stratifié strict sur questions_ref.jsonl (val et test restent 100% isolés)
    n_classes = len(unique_labels)
    X_train, X_temp, y_train, y_temp = train_test_split(
        texts, y, test_size=n_classes * 2, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=n_classes, stratify=y_temp, random_state=SEED
    )

    # 2. Injection des exemples supplémentaires UNIQUEMENT dans X_train
    if extra_train_path.exists():
        extra_texts, extra_intents = load_questions(extra_train_path)
        for t, intent in zip(extra_texts, extra_intents):
            if intent in label2id:
                X_train.append(t)
                y_train.append(label2id[intent])

    print(f"Split stratifié -> train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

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

    # 3. Taux d'apprentissage différentiel (encodeur pré-entraîné vs tête aléatoire)
    optimizer_grouped_parameters = [
        {"params": model.roberta.parameters(), "lr": ENCODER_LR},
        {"params": model.classifier.parameters(), "lr": HEAD_LR},
    ]
    optimizer = AdamW(optimizer_grouped_parameters, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    best_val_f1 = -1.0
    model_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        val_true, val_pred = evaluate_model(model, val_loader, device)
        val_f1 = f1_score(val_true, val_pred, average="macro", zero_division=0)
        avg_loss = total_loss / len(train_loader)
        print(f"Époque {epoch:02d}/{EPOCHS:02d} | Loss={avg_loss:.4f} | Val F1-macro={val_f1:.4f}")

        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)

    # 4. Évaluation finale sur le jeu de test isolé
    best_model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    test_true, test_pred = evaluate_model(best_model, test_loader, device)
    test_f1_macro = f1_score(test_true, test_pred, average="macro", zero_division=0)
    cm = confusion_matrix(test_true, test_pred).tolist()

    print("\n=== ÉVALUATION FINALE SUR LE JEU DE TEST ===")
    print(f"F1-macro Test : {test_f1_macro:.4f} (Objectif Jalon 1 >= 0.80)")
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

    metrics_payload = {
        "model_name": MODEL_NAME,
        "seed": SEED,
        "split_sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "best_val_f1_macro": round(best_val_f1, 4),
        "test_f1_macro": round(test_f1_macro, 4),
        "labels": unique_labels,
        "confusion_matrix": cm,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nModèle sauvegardé dans {model_dir} et métriques dans {metrics_path}")


if __name__ == "__main__":
    train_and_evaluate()