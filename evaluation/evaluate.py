"""Evaluate a saved ETHE checkpoint on a prepared JSONL split.

Reports token-weighted cross entropy and perplexity. These are corpus-specific
metrics and must not be interpreted as a general intelligence score.
"""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from inference.engine import _config_from_checkpoint
from model.aether import AetherModel
from tokenizer.sentencepiece_tokenizer import SentencePieceTokenizer


def read_texts(path):
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSONL tidak valid pada baris {line_number}.") from exc
        text = item.get("text") if isinstance(item, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Field text kosong/tidak valid pada baris {line_number}.")
        rows.append(text.strip())
    if not rows:
        raise ValueError("Split evaluasi kosong.")
    return rows


@torch.inference_mode()
def evaluate_checkpoint(checkpoint_path, tokenizer_path, data_path, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint harus berupa dictionary.")
    config = _config_from_checkpoint(checkpoint)
    tokenizer = SentencePieceTokenizer(tokenizer_path)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Vocabulary tokenizer tidak cocok dengan konfigurasi checkpoint.")

    model = AetherModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    total_nll = 0.0
    total_tokens = 0
    evaluated_records = 0
    for text in read_texts(data_path):
        token_ids = tokenizer.encode(text)
        if len(token_ids) < 2:
            continue
        # Non-overlapping context windows. Each target token is scored once.
        for start in range(0, len(token_ids) - 1, config.context_length):
            chunk = token_ids[start:start + config.context_length + 1]
            if len(chunk) < 2:
                continue
            inputs = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
            targets = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
            logits = model(inputs)
            nll = F.cross_entropy(
                logits.reshape(-1, config.vocab_size),
                targets.reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tokens += targets.numel()
        evaluated_records += 1

    if total_tokens == 0:
        raise ValueError("Tidak ada token target yang dapat dievaluasi.")
    mean_loss = total_nll / total_tokens
    return {
        "checkpoint": str(checkpoint_path),
        "dataset": str(data_path),
        "records_evaluated": evaluated_records,
        "tokens_evaluated": total_tokens,
        "cross_entropy": mean_loss,
        "perplexity": math.exp(min(mean_loss, 80.0)),
        "metric_note": "Corpus-specific next-token metrics; not a general capability score.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="releases/v0.6/tokenizer/tokenizer.model")
    parser.add_argument("--data", default="data/processed/test.jsonl")
    parser.add_argument("--output", default="evaluation/results/latest.json")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    output = Path(args.output)
    protected_inputs = {Path(args.checkpoint).resolve(), Path(args.tokenizer).resolve(), Path(args.data).resolve()}
    if output.resolve() in protected_inputs:
        parser.error("--output tidak boleh menimpa checkpoint, tokenizer, atau data evaluasi")
    result = evaluate_checkpoint(args.checkpoint, args.tokenizer, args.data, args.device)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
