"""Train ETHE from a plain-text corpus.

Run from the repository root:
    python -m training.train
"""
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
EPOCHS = 30
LEARNING_RATE = 3e-4
VALIDATION_RATIO = 0.1
CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_PATH = CHECKPOINT_DIR / "ethe_v0_3_latest.pt"
VOCAB_PATH = CHECKPOINT_DIR / "vocab.json"
DATA_PATH = Path("data/dataset.txt")


def split_text(text, validation_ratio=VALIDATION_RATIO, block_size=BLOCK_SIZE):
    """Split chronologically while ensuring validation characters exist in train vocab."""
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio harus berada di antara 0 dan 1.")

    split_at = int(len(text) * (1.0 - validation_ratio))
    while split_at < len(text):
        train_chars = set(text[:split_at])
        unseen = set(text[split_at:]) - train_chars
        if not unseen:
            break
        # Move the boundary past the first occurrence of every unseen character.
        split_at = max(split_at, max(text.find(char) + 1 for char in unseen))

    train_text, validation_text = text[:split_at], text[split_at:]
    if len(train_text) <= block_size or len(validation_text) <= block_size:
        raise ValueError(
            "Dataset terlalu pendek setelah memastikan vocabulary validasi "
            f"tercakup (block_size={block_size}). Tambahkan data atau sesuaikan "
            "validation_ratio/block_size."
        )
    return train_text, validation_text


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            token_count = targets.numel()
            total_loss += loss.item() * token_count
            total_tokens += token_count
    return total_loss / max(total_tokens, 1)


def main():
    set_seed(SEED)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

    text = DATA_PATH.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("Dataset kosong. Isi data/dataset.txt terlebih dahulu.")

    # Split the raw stream BEFORE creating windows to prevent overlap leakage.
    train_text, validation_text = split_text(text)

    tokenizer = CharacterTokenizer(text=train_text)
    tokenizer.encode(validation_text)  # fail early if vocabulary coverage regresses
    tokenizer.save(str(VOCAB_PATH))

    train_dataset = TextDataset(train_text, tokenizer, BLOCK_SIZE)
    validation_dataset = TextDataset(validation_text, tokenizer, BLOCK_SIZE)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = AetherConfig(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=128,
        num_layers=2,
        num_heads=4,
        context_length=BLOCK_SIZE,
        dropout=0.1,
    )
    model = AetherModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 0
    train_losses, validation_losses = [], []
    if CHECKPOINT_PATH.exists():
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        if checkpoint.get("config") != config.to_dict():
            raise ValueError(
                "Checkpoint configuration differs from the current model. "
                "Move the old checkpoint aside or use a matching configuration."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        train_losses = checkpoint.get("train_losses", [])
        validation_losses = checkpoint.get("validation_losses", [])
        print(f"Melanjutkan training dari epoch {start_epoch + 1}")

    print(f"Device: {device} | Vocabulary: {tokenizer.vocab_size}")
    print(f"Training samples: {len(train_dataset)} | Validation samples: {len(validation_dataset)}")

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        total_loss, total_tokens = 0.0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            count = targets.numel()
            total_loss += loss.item() * count
            total_tokens += count

        train_loss = total_loss / max(total_tokens, 1)
        validation_loss = evaluate(model, validation_loader, criterion, device)
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)
        perplexity = math.exp(min(validation_loss, 20.0))
        print(
            f"Epoch {epoch + 1}/{EPOCHS} | train={train_loss:.4f} "
            f"| val={validation_loss:.4f} | perplexity={perplexity:.2f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_losses": train_losses,
            "validation_losses": validation_losses,
            "config": config.to_dict(),
        }
        temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, CHECKPOINT_PATH)

    print(f"Training selesai. Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
