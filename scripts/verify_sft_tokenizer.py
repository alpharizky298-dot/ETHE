"""Verify ETHE's assistant-only SFT masking against the pinned Qwen3.5 tokenizer.

This downloads the processor/tokenizer, but does not download model weights or train.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml
from transformers import AutoProcessor

from ethe.training.sft import encode_conversations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/model/qwen3.5-2b-base.yaml"),
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    if args.max_length < 8:
        parser.error("--max-length must be at least 8")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not config.get("model_id"):
        raise ValueError("config must define model_id and immutable revision")
    revision = config.get("revision")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
        raise ValueError("revision must be a 40-character hexadecimal commit SHA")
    if type(config.get("trust_remote_code", False)) is not bool:
        raise ValueError("trust_remote_code must be a YAML boolean")
    if config.get("trust_remote_code", False):
        raise ValueError("trust_remote_code is disabled by ETHE security policy")

    print(f"Loading tokenizer: {config['model_id']}@{config['revision']}")
    processor = AutoProcessor.from_pretrained(
        config["model_id"],
        revision=config["revision"],
        trust_remote_code=config.get("trust_remote_code", False),
        local_files_only=args.local_files_only,
    )
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("processor does not expose a tokenizer")
    if not getattr(tokenizer, "chat_template", None):
        raise RuntimeError("tokenizer has no chat_template")

    assistant_text = "ETHE tokenizer supervision check."
    records = [
        {
            "messages": [
                {"role": "user", "content": "Reply with the verification sentence."},
                {"role": "assistant", "content": assistant_text},
            ]
        }
    ]
    encoded = encode_conversations(records, tokenizer, max_length=args.max_length)
    example = encoded[0]
    supervised = [token for token in example["labels"] if token != -100]
    if not supervised:
        raise RuntimeError("no assistant tokens were selected for SFT")
    if len(example["input_ids"]) != len(example["labels"]):
        raise RuntimeError("input_ids and labels lengths differ")
    decoded = tokenizer.decode(supervised, skip_special_tokens=False)
    if assistant_text not in decoded:
        raise RuntimeError(
            "assistant target text is missing from supervised tokens; "
            f"decoded supervised text was: {decoded!r}"
        )

    print("\nETHE QWEN3.5 TOKENIZER SFT CHECK: PASS")
    print(f"Model: {config['model_id']}")
    print(f"Revision: {config['revision']}")
    print(f"Tokenizer: {type(tokenizer).__name__}")
    print(f"Input tokens: {len(example['input_ids'])}")
    print(f"Supervised assistant tokens: {len(supervised)}")
    print(f"Decoded supervised text: {decoded!r}")


if __name__ == "__main__":
    main()
