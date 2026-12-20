"""Train a new ETHE v0.6-compatible checkpoint from the repository corpus.

Run from the repository root:
    python -m training.train_v06

This creates new files under checkpoints/ and training/runs/. It never overwrites
the published releases/v0.6 checkpoint.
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
from tokenizer.sentencepiece_tokenizer import SentencePieceTokenizer
from training.dataset import TextDataset

SEED = 42
BATCH_SIZE = 8
BLOCK_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 3e-4
VALIDATION_RATIO = 0.15
PATIENCE = 3
DATA_PATH = Path(os.environ.get("ETHE_DATA_PATH", "data/dataset.txt"))
TOKENIZER_PATH = Path("releases/v0.6/tokenizer/tokenizer.model")
CHECKPOINT_DIR = Path("checkpoints")
BEST_PATH = CHECKPOINT_DIR / "ethe_v0_6_retrained_best.pt"
LATEST_PATH = CHECKPOINT_DIR / "ethe_v0_6_retrained_latest.pt"
METRICS_PATH = Path("training/runs/ethe_v0_6_retrained_metrics.json")


def read_records(path):
    text = path.read_text(encoding="utf-8").strip()
    records = [part.strip() for part in text.split("\n\n") if part.strip()]
    if len(records) < 5:
        raise ValueError("Dataset perlu minimal 5 record yang dipisahkan baris kosong.")
    return records


def split_records(records):
    shuffled = list(records)
    random.Random(SEED).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * VALIDATION_RATIO))
    validation = shuffled[:validation_count]
    training = shuffled[validation_count:]
    if len(training) < 2:
        raise ValueError("Record training terlalu sedikit.")
    return training, validation


def set_seed():
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    token_count = 0
    with torch.inference_mode():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            count = targets.numel()
            loss_sum += loss.item() * count
            token_count += count
    if token_count == 0:
        raise ValueError("Validation loader kosong; tambahkan data validasi.")
    return loss_sum / token_count


def save_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main():
    set_seed()
    for required_path in (DATA_PATH, TOKENIZER_PATH):
        if not required_path.is_file():
            raise FileNotFoundError(f"File tidak ditemukan: {required_path}")

    records = read_records(DATA_PATH)
    train_records, validation_records = split_records(records)
    train_text = "\n\n".join(train_records) + "\n\n"
    validation_text = "\n\n".join(validation_records) + "\n\n"
    tokenizer = SentencePieceTokenizer(TOKENIZER_PATH)

    train_dataset = TextDataset(train_text, tokenizer, BLOCK_SIZE)
    validation_dataset = TextDataset(validation_text, tokenizer, BLOCK_SIZE)
    if not train_dataset or not validation_dataset:
        raise ValueError("Dataset train/validation kosong setelah tokenisasi.")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = AetherConfig(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=128,
        num_layers=4,
        num_heads=4,
        context_length=BLOCK_SIZE,
        dropout=0.1,
    )
    model = AetherModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_losses, validation_losses = [], []
    best_validation = float("inf")
    best_epoch = -1
    stale_epochs = 0

    print(f"Device: {device} | records: {len(records)}")
    print(f"Train windows: {len(train_dataset)} | validation windows: {len(validation_dataset)}")
    print(f"Vocabulary: {tokenizer.vocab_size}")

    for epoch in range(EPOCHS):
        model.train()
        loss_sum = 0.0
        token_count = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            count = targets.numel()
            loss_sum += loss.item() * count
            token_count += count

        train_loss = loss_sum / max(token_count, 1)
        validation_loss = evaluate(model, validation_loader, criterion, device)
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)
        improved = validation_loss < best_validation
        best_validation = min(best_validation, validation_loss)
        if improved:
            best_epoch = epoch + 1
            stale_epochs = 0
        else:
            stale_epochs += 1

        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_losses": train_losses,
            "validation_losses": validation_losses,
            "config": config.to_dict(),
            "best_validation_loss": best_validation,
            "training_version": "v0.6-reproduction",
        }
        save_checkpoint(LATEST_PATH, payload)
        if improved:
            save_checkpoint(BEST_PATH, payload)

        metrics = {
            "version": "ETHE-v0.6-reproduction",
            "seed": SEED,
            "dataset": str(DATA_PATH),
            "tokenizer": str(TOKENIZER_PATH),
            "records_total": len(records),
            "records_train": len(train_records),
            "records_validation": len(validation_records),
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation,
            "train_losses": train_losses,
            "validation_losses": validation_losses,
            "config": config.to_dict(),
        }
        METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"Epoch {epoch + 1}/{EPOCHS} | train={train_loss:.4f} "
            f"| val={validation_loss:.4f} | best={best_validation:.4f}"
        )
        if stale_epochs >= PATIENCE:
            print(f"Early stopping setelah {PATIENCE} epoch tanpa perbaikan.")
            break

    print(f"Best checkpoint baru: {BEST_PATH}")
    print(f"Metrics: {METRICS_PATH}")
    print("Checkpoint rilis releases/v0.6 tidak diubah.")


if __name__ == "__main__":
    main()
