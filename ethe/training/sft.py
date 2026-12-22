"""Text-only supervised fine-tuning data helpers.

The training backend is imported lazily so ETHE's core package remains lightweight.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol


class ChatTokenizer(Protocol):
    """Minimal tokenizer interface used by the SFT formatter."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> Any: ...


def read_sft_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read prepared conversation JSONL and reject malformed or empty datasets."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"SFT dataset not found: {source}")
    if source.suffix.lower() != ".jsonl":
        raise ValueError("SFT dataset must use the .jsonl format")

    records: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source.name}:{line_number}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{source.name}:{line_number}: row must be an object")
            messages = record.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{source.name}:{line_number}: invalid messages list")
            if not isinstance(messages[-1], dict) or messages[-1].get("role") != "assistant":
                raise ValueError(f"{source.name}:{line_number}: final message must be assistant")
            for message in messages:
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in {"system", "user", "assistant"}
                    or not isinstance(message.get("content"), str)
                    or not message["content"].strip()
                ):
                    raise ValueError(f"{source.name}:{line_number}: invalid message")
            records.append(record)
    if not records:
        raise ValueError(f"SFT dataset is empty: {source}")
    return records


def encode_conversations(
    records: list[dict[str, Any]],
    tokenizer: ChatTokenizer,
    *,
    max_length: int,
) -> list[dict[str, list[int]]]:
    """Render conversations with the base model's own chat template.

    This initial SFT baseline supervises all rendered tokens. Assistant-only masking
    is intentionally deferred until template-specific boundary tests exist.
    """
    if max_length < 8:
        raise ValueError("max_length must be at least 8 tokens")
    encoded: list[dict[str, list[int]]] = []
    for index, record in enumerate(records, start=1):
        messages = record.get("messages")
        if not isinstance(messages, list):
            raise ValueError(f"record {index}: messages must be a list")
        rendered_messages = [
            {"role": message["role"], "content": message["content"]}
            for message in messages
        ]
        token_ids = tokenizer.apply_chat_template(
            rendered_messages,
            tokenize=True,
            add_generation_prompt=False,
        )
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        if not isinstance(token_ids, list) or not token_ids:
            raise ValueError(f"record {index}: chat template produced no tokens")
        token_ids = [int(token) for token in token_ids[:max_length]]
        if len(token_ids) < 2:
            raise ValueError(f"record {index}: fewer than two tokens after truncation")
        encoded.append({"input_ids": token_ids, "labels": token_ids.copy()})
    return encoded


def create_lora_config(
    *,
    rank: int,
    alpha: int,
    dropout: float,
):
    """Create a PEFT LoRA config without importing PEFT at package import time."""
    if rank < 1 or alpha < 1:
        raise ValueError("LoRA rank and alpha must be positive")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("LoRA dropout must be in [0, 1)")
    try:
        from peft import LoraConfig
    except ImportError as exc:
        message = "Install training dependencies to use LoRA: pip install -e '.[training]'"
        raise ImportError(message) from exc
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules="all-linear",
        bias="none",
    )
