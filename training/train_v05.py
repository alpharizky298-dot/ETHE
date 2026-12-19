"""ETHE v0.5 trainer: record-level split, early stopping, and best checkpoint.

Run from the repository root:
    python -m training.train_v05

Input: data/dataset_v0_4.txt (or set ETHE_DATA_PATH).
The source corpus is split by complete blank-line-separated records so a
validation record is not cut in the middle. This is still a small experimental
character-level language model, not a production chatbot.
"""
import json
import math
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model.aether import AetherModel
from model.config import AetherConfig
from tokenizer.tokenizer import CharacterTokenizer
from training.dataset import TextDataset

SEED = 42
BATCH_SIZE = 16
BLOCK_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.1
VALIDATION_RATIO = 0.15
PATIENCE = 3
DATA_PATH = Path(os.environ.get("ETHE_DATA_PATH", "data/dataset_v0_4.txt"))
CHECKPOINT_DIR = Path("checkpoints")
BEST_PATH = CHECKPOINT_DIR / "ethe_v0_5_best.pt"
LATEST_PATH = CHECKPOINT_DIR / "ethe_v0_5_latest.pt"
VOCAB_PATH = CHECKPOINT_DIR / "vocab_v0_5.json"
METRICS_PATH = Path("training/runs/ethe_v0_5_metrics.json")


def read_records(path: Path):
    raw = path.read_text(encoding="utf-8").strip()
    records = [part.strip() for part in raw.split("\n\n") if part.strip()]
    if len(records) < 5:
        raise ValueError(
            "Dataset perlu minimal 5 record yang dipisahkan satu baris kosong. "
            "Gunakan format User:/Assistant: seperti dataset ETHE."
        )
    return records


def split_records(records):
    rng = random.Random(SEED)
    records = list(records)
    rng.shuffle(records)
    val_count = max(1, round(len(records) * VALIDATION_RATIO))
    validation_records = records[:val_count]
    train_records = records[val_count:]
    if len(train_records) < 2:
        raise ValueError("Record training terlalu sedikit.")
    return train_records, validation_records


def set_seed():
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    token_count = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            n = y.numel()
            loss_sum += loss.item() * n
            token_count += n
    return loss_sum / max(token_count, 1)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main():
    set_seed()
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATA_PATH}. "
            "Letakkan data/dataset_v0_4.txt atau atur ETHE_DATA_PATH."
        )

    records = read_records(DATA_PATH)
    train_records, validation_records = split_records(records)
    train_text = "\n\n".join(train_records) + "\n\n"
    validation_text = "\n\n".join(validation_records) + "\n\n"

    # Build vocabulary from the full corpus to avoid validation OOV characters.
    tokenizer = CharacterTokenizer(text=train_text + validation_text)
    tokenizer.save(str(VOCAB_PATH))

    train_dataset = TextDataset(train_text, tokenizer, BLOCK_SIZE)
    validation_dataset = TextDataset(validation_text, tokenizer, BLOCK_SIZE)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = AetherConfig(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=128,
        num_layers=2,
        num_heads=4,
        context_length=BLOCK_SIZE,
        dropout=0.2,
    )
    model = AetherModel(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss()

    train_losses, validation_losses = [], []
    best_validation = float("inf")
    best_epoch = -1
    stale_epochs = 0

    print(f"Device: {device}")
    print(f"Records: {len(records)} | train: {len(train_records)} | validation: {len(validation_records)}")
    print(f"Vocabulary: {tokenizer.vocab_size} | parameters: {sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(EPOCHS):
        model.train()
        loss_sum = 0.0
        tokens_seen = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = y.numel()
            loss_sum += loss.item() * count
            tokens_seen += count

        train_loss = loss_sum / max(tokens_seen, 1)
        val_loss = evaluate(model, validation_loader, criterion, device)
        train_losses.append(train_loss)
        validation_losses.append(val_loss)
        improved = val_loss < best_validation

        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_losses": train_losses,
            "validation_losses": validation_losses,
            "config": config.to_dict(),
            "best_validation_loss": min(best_validation, val_loss),
            "training_version": "v0.5",
        }
        save_checkpoint(LATEST_PATH, payload)

        if improved:
            best_validation = val_loss
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(BEST_PATH, payload)
        else:
            stale_epochs += 1

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | train={train_loss:.4f} "
            f"| val={val_loss:.4f} | best_val={best_validation:.4f}"
        )

        metrics = {
            "version": "v0.5",
            "device": str(device),
            "records_total": len(records),
            "records_train": len(train_records),
            "records_validation": len(validation_records),
            "best_epoch": best_epoch + 1,
            "best_validation_loss": best_validation,
            "train_losses": train_losses,
            "validation_losses": validation_losses,
            "config": config.to_dict(),
        }
        METRICS_PATH.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        if stale_epochs >= PATIENCE:
            print(f"Early stopping: validation tidak membaik selama {PATIENCE} epoch.")
            break

    print(f"Best checkpoint: {BEST_PATH}")
    print(f"Metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
