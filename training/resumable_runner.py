"""Resumable, bounded ETHE training runner for Colab or a local GPU.

Input JSONL files must be produced by training.data_pipeline.
This runner never modifies releases/v0.6.
"""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model.aether import AetherModel
from model.config import AetherConfig
from tokenizer.sentencepiece_tokenizer import SentencePieceTokenizer


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl_tokens(path, tokenizer):
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSONL tidak valid pada baris {line_no}") from exc
        text = item.get("text") if isinstance(item, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Field text tidak valid pada baris {line_no}")
        ids = tokenizer.encode(text.strip())
        if len(ids) >= 2:
            rows.extend(ids)
    if len(rows) < 3:
        raise ValueError(f"Token pada {path} terlalu sedikit untuk training/evaluasi")
    return torch.tensor(rows, dtype=torch.long)


def make_windows(tokens, context):
    if tokens.numel() <= context:
        raise ValueError(f"Jumlah token ({tokens.numel()}) harus lebih besar dari context ({context})")
    return tokens.numel() - context


def get_batch(tokens, indices, context, device):
    x = torch.stack([tokens[int(i):int(i) + context] for i in indices])
    y = torch.stack([tokens[int(i) + 1:int(i) + context + 1] for i in indices])
    return x.to(device), y.to(device)


def atomic_save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_checkpoint(path, device):
    # weights_only=True prevents arbitrary pickle code execution.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != 1:
        raise ValueError("Format checkpoint runner tidak dikenal")
    return checkpoint


def evaluate(model, tokens, context, device):
    """Score each next-token target exactly once using non-overlapping windows."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for start in range(0, tokens.numel() - 1, context):
            chunk = tokens[start:start + context + 1]
            if chunk.numel() < 2:
                continue
            x = chunk[:-1].unsqueeze(0).to(device)
            y = chunk[1:].unsqueeze(0).to(device)
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
            )
            total_loss += float(loss.item())
            total_tokens += y.numel()
    if not total_tokens:
        raise ValueError("Validation tidak menghasilkan token target")
    return total_loss / total_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="data/processed/train.jsonl")
    parser.add_argument("--validation", default="data/processed/validation.jsonl")
    parser.add_argument("--tokenizer", default="releases/v0.6/tokenizer/tokenizer.model")
    parser.add_argument("--output-dir", default="training/runs/v0.7")
    parser.add_argument("--resume", default=None, help="Path checkpoint latest untuk melanjutkan")
    parser.add_argument("--steps-per-session", type=int, default=500)
    parser.add_argument("--max-minutes", type=float, default=90)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    args = parser.parse_args()

    if args.steps_per_session < 1 or args.steps_per_session > 500:
        parser.error("--steps-per-session harus 1..500 (batas kebijakan sesi)")
    if not math.isfinite(args.max_minutes) or not 1 <= args.max_minutes <= 90:
        parser.error("--max-minutes harus finite dan 1..90")
    if min(args.epochs, args.batch_size, args.context_length, args.checkpoint_every) < 1:
        parser.error("epochs, batch-size, context-length, checkpoint-every harus positif")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate harus finite dan positif")

    for path in (args.train, args.validation, args.tokenizer):
        if not Path(path).is_file():
            raise FileNotFoundError(f"File tidak ditemukan: {path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = output_dir / "latest.pt"
    best_path = output_dir / "best.pt"
    metrics_path = output_dir / "metrics.json"
    if not args.resume and any(path.exists() for path in (latest_path, best_path, metrics_path)):
        raise FileExistsError(
            f"Output training sudah berisi artefak di {output_dir}. "
            "Gunakan --resume untuk melanjutkan checkpoint atau pilih output-dir baru."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = SentencePieceTokenizer(args.tokenizer)
    train_tokens = read_jsonl_tokens(args.train, tokenizer)
    validation_tokens = read_jsonl_tokens(args.validation, tokenizer)
    train_windows = make_windows(train_tokens, args.context_length)
    make_windows(validation_tokens, args.context_length)
    batches = math.ceil(train_windows / args.batch_size)

    data_hash = hashlib.sha256(
        (sha256_file(args.train) + sha256_file(args.validation)).encode("ascii")
    ).hexdigest()
    tokenizer_hash = sha256_file(args.tokenizer)
    config = AetherConfig(
        vocab_size=tokenizer.vocab_size,
        embedding_dim=args.embedding_dim,
        num_layers=args.layers,
        num_heads=args.heads,
        context_length=args.context_length,
        dropout=0.1,
    )
    config_dict = config.to_dict()
    model = AetherModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    start_epoch, batch_offset, global_step = 0, 0, 0
    best_validation = float("inf")
    if args.resume:
        checkpoint = load_checkpoint(args.resume, device)
        if checkpoint["config"] != config_dict:
            raise ValueError("Konfigurasi model berbeda dari checkpoint; resume dibatalkan")
        if checkpoint["tokenizer_sha256"] != tokenizer_hash or checkpoint["dataset_sha256"] != data_hash:
            raise ValueError("Hash tokenizer/dataset berbeda; resume dibatalkan")
        if int(checkpoint.get("batch_size", -1)) != args.batch_size:
            raise ValueError("Batch size berbeda/tidak tercatat pada checkpoint; resume dibatalkan")
        if int(checkpoint.get("seed", -1)) != args.seed:
            raise ValueError("Seed berbeda/tidak tercatat pada checkpoint; resume dibatalkan")
        saved_lr = float(checkpoint.get("learning_rate", float("nan")))
        if not math.isfinite(saved_lr) or not math.isclose(saved_lr, args.learning_rate, rel_tol=0.0, abs_tol=1e-15):
            raise ValueError("Learning rate berbeda/tidak valid pada checkpoint; resume dibatalkan")
        start_epoch = int(checkpoint["epoch"])
        batch_offset = int(checkpoint["batch_offset"])
        if start_epoch < 0 or start_epoch > args.epochs:
            raise ValueError("Epoch cursor checkpoint berada di luar rentang training")
        if not 0 <= batch_offset < batches:
            raise ValueError("Posisi batch checkpoint tidak valid")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        global_step = int(checkpoint["global_step"])
        best_validation = float(checkpoint["best_validation_loss"])
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        print(f"Resume: epoch={start_epoch + 1}, batch_offset={batch_offset}, global_step={global_step}")
    else:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)

    steps_this_session = 0
    cursor_epoch, cursor_offset = start_epoch, batch_offset
    started = time.monotonic()
    last_train_loss = None
    last_validation = None
    model.train()

    for epoch in range(start_epoch, args.epochs):
        generator = torch.Generator().manual_seed(args.seed + epoch)
        permutation = torch.randperm(train_windows, generator=generator)
        batches = math.ceil(train_windows / args.batch_size)
        if epoch == start_epoch and batch_offset >= batches:
            raise ValueError("Posisi batch checkpoint tidak valid")
        for batch_index in range(batch_offset if epoch == start_epoch else 0, batches):
            if steps_this_session >= args.steps_per_session:
                break
            if (time.monotonic() - started) >= args.max_minutes * 60:
                break
            indices = permutation[batch_index * args.batch_size:(batch_index + 1) * args.batch_size]
            if indices.numel() == 0:
                continue
            x, y = get_batch(train_tokens, indices, args.context_length, device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            global_step += 1
            steps_this_session += 1
            last_train_loss = float(loss.item())
            next_epoch, next_offset = epoch, batch_index + 1
            if next_offset >= batches:
                next_epoch, next_offset = epoch + 1, 0
            cursor_epoch, cursor_offset = next_epoch, next_offset

            if global_step % args.checkpoint_every == 0 or steps_this_session == args.steps_per_session:
                last_validation = evaluate(model, validation_tokens, args.context_length, device)
                improved = last_validation < best_validation
                best_validation = min(best_validation, last_validation)
                payload = {
                    "format_version": 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": next_epoch,
                    "batch_offset": next_offset,
                    "global_step": global_step,
                    "best_validation_loss": best_validation,
                    "last_validation_loss": last_validation,
                    "last_train_loss": last_train_loss,
                    "config": config_dict,
                    "tokenizer_sha256": tokenizer_hash,
                    "dataset_sha256": data_hash,
                    "code_commit": os.environ.get("GITHUB_SHA", "local-or-colab"),
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                    "seed": args.seed,
                    "learning_rate": args.learning_rate,
                    "batch_size": args.batch_size,
                }
                atomic_save_checkpoint(latest_path, payload)
                if improved:
                    atomic_save_checkpoint(best_path, payload)
                metrics = {
                    "global_step": global_step,
                    "epoch_next": next_epoch,
                    "batch_offset_next": next_offset,
                    "train_loss_last_batch": last_train_loss,
                    "validation_cross_entropy": last_validation,
                    "validation_perplexity": math.exp(min(last_validation, 80.0)),
                    "best_validation_cross_entropy": best_validation,
                    "device": str(device),
                    "steps_this_session": steps_this_session,
                    "session_elapsed_seconds": round(time.monotonic() - started, 2),
                    "dataset_sha256": data_hash,
                    "tokenizer_sha256": tokenizer_hash,
                }
                metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                print(json.dumps(metrics, ensure_ascii=False))
            if steps_this_session >= args.steps_per_session or (time.monotonic() - started) >= args.max_minutes * 60:
                break
        else:
            batch_offset = 0
            continue
        if steps_this_session >= args.steps_per_session or (time.monotonic() - started) >= args.max_minutes * 60:
            break
        batch_offset = 0

    # Persist the exact resume cursor at session end, even between periodic checkpoints.
    final_validation = evaluate(model, validation_tokens, args.context_length, device)
    improved = final_validation < best_validation
    best_validation = min(best_validation, final_validation)
    final_payload = {
        "format_version": 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": cursor_epoch,
        "batch_offset": cursor_offset,
        "global_step": global_step,
        "best_validation_loss": best_validation,
        "last_validation_loss": final_validation,
        "last_train_loss": last_train_loss,
        "config": config_dict,
        "tokenizer_sha256": tokenizer_hash,
        "dataset_sha256": data_hash,
        "code_commit": os.environ.get("GITHUB_SHA", "local-or-colab"),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
    }
    atomic_save_checkpoint(latest_path, final_payload)
    if improved or not best_path.exists():
        atomic_save_checkpoint(best_path, final_payload)
    metrics = {
        "global_step": global_step,
        "epoch_next": cursor_epoch,
        "batch_offset_next": cursor_offset,
        "train_loss_last_batch": last_train_loss,
        "validation_cross_entropy": final_validation,
        "validation_perplexity": math.exp(min(final_validation, 80.0)),
        "best_validation_cross_entropy": best_validation,
        "device": str(device),
        "steps_this_session": steps_this_session,
        "session_elapsed_seconds": round(time.monotonic() - started, 2),
        "dataset_sha256": data_hash,
        "tokenizer_sha256": tokenizer_hash,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Training session selesai: {steps_this_session} steps; total={global_step}")
    print(f"Latest: {latest_path}")
    print(f"Best: {best_path}")
    print("Rilis v0.6 tidak diubah.")


if __name__ == "__main__":
    main()
