"""Text-only supervised fine-tuning data helpers.

The training backend is imported lazily so ETHE's core package remains lightweight.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from ethe.data.conversations import (
    MAX_DATASET_BYTES,
    MAX_MESSAGE_CHARS,
    MAX_MESSAGES_PER_CONVERSATION,
    MAX_RECORD_BYTES,
    MAX_RECORDS,
)
from ethe.data.provenance import (
    is_explicit_license,
    is_explicit_source,
    license_requires_review,
)
from ethe.data.sensitive_data import require_clean_report, scan_text_items


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects instead of silently accepting the last key."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


class ChatTokenizer(Protocol):
    """Minimal tokenizer interface used by the SFT formatter."""

    chat_template: Any

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        return_dict: bool,
        return_assistant_tokens_mask: bool,
        chat_template: str,
    ) -> Any: ...


def read_sft_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read prepared conversation JSONL and reject malformed or empty datasets."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"SFT dataset not found: {source}")
    if source.suffix.lower() != ".jsonl":
        raise ValueError("SFT dataset must use the .jsonl format")

    if source.stat().st_size > MAX_DATASET_BYTES:
        raise ValueError(f"dataset exceeds maximum size of {MAX_DATASET_BYTES} bytes")

    records: list[dict[str, Any]] = []
    sensitive_items: list[tuple[str, str]] = []
    with source.open("r", encoding="utf-8-sig") as handle:
        for line_number in range(1, MAX_RECORDS + 2):
            line = handle.readline(MAX_RECORD_BYTES + 2)
            if not line:
                break
            if len(line.encode("utf-8")) > MAX_RECORD_BYTES:
                raise ValueError(
                    f"{source.name}:{line_number}: record exceeds {MAX_RECORD_BYTES} bytes"
                )
            if not line.strip():
                continue
            if len(records) >= MAX_RECORDS:
                raise ValueError(f"dataset exceeds maximum of {MAX_RECORDS} records")
            try:
                record = json.loads(line, object_pairs_hook=_reject_duplicate_json_keys)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source.name}:{line_number}: invalid JSON") from exc
            except ValueError as exc:
                raise ValueError(f"{source.name}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{source.name}:{line_number}: row must be an object")
            messages = record.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                raise ValueError(f"{source.name}:{line_number}: invalid messages list")
            if len(messages) > MAX_MESSAGES_PER_CONVERSATION:
                raise ValueError(
                    f"{source.name}:{line_number}: message count exceeds "
                    f"{MAX_MESSAGES_PER_CONVERSATION}"
                )
            if not isinstance(messages[-1], dict) or messages[-1].get("role") != "assistant":
                raise ValueError(f"{source.name}:{line_number}: final message must be assistant")
            for message in messages:
                if (
                    not isinstance(message, dict)
                    or not isinstance(message.get("role"), str)
                    or message.get("role") not in {"system", "user", "assistant"}
                    or not isinstance(message.get("content"), str)
                    or not message["content"].strip()
                    or len(message["content"]) > MAX_MESSAGE_CHARS
                ):
                    raise ValueError(
                        f"{source.name}:{line_number}: invalid message or content exceeds "
                        f"{MAX_MESSAGE_CHARS} characters"
                    )

            if not any(message["role"] == "user" for message in messages):
                raise ValueError(
                    f"{source.name}:{line_number}: conversation must contain a user message"
                )
            expected_role = "user"
            for index, message in enumerate(messages):
                role = message["role"]
                if role == "system":
                    if index != 0:
                        raise ValueError(
                            f"{source.name}:{line_number}: system message is only allowed "
                            "at the beginning"
                        )
                    continue
                if role != expected_role:
                    raise ValueError(
                        f"{source.name}:{line_number}: expected {expected_role} "
                        f"at message {index + 1}, got {role}"
                    )
                expected_role = "assistant" if expected_role == "user" else "user"

            # The SFT entry point can be called without the preparation pipeline,
            # so enforce the minimum provenance gate again at the training boundary.
            source_name = record.get("source")
            license_name = record.get("license")
            if not is_explicit_source(source_name):
                raise ValueError(
                    f"{source.name}:{line_number}: explicit source provenance is required"
                )
            if license_requires_review(license_name):
                raise ValueError(
                    f"{source.name}:{line_number}: license review is required before training"
                )
            if not is_explicit_license(license_name):
                raise ValueError(
                    f"{source.name}:{line_number}: explicit license metadata is required"
                )

            row_location = f"record[{line_number:06d}]"
            for message_index, message in enumerate(messages, start=1):
                sensitive_items.append(
                    (f"{row_location}.message[{message_index:03d}]", message["content"])
                )
            for field in ("source", "license", "id"):
                value = record.get(field)
                if isinstance(value, str):
                    sensitive_items.append((f"{row_location}.{field}", value))
            records.append(record)
    require_clean_report(scan_text_items(sensitive_items))
    if not records:
        raise ValueError(f"SFT dataset is empty: {source}")
    return records


def _conversation_fingerprint(record: Mapping[str, Any]) -> str:
    """Hash canonical role/content messages, excluding non-semantic metadata."""
    messages = record.get("messages")
    if not isinstance(messages, list):
        raise ValueError("SFT conversation is missing a messages list")
    canonical = [
        {"role": message["role"], "content": message["content"]}
        for message in messages
    ]
    payload = json.dumps(
        canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_sft_splits(
    train_records: list[dict[str, Any]],
    validation_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]] | None = None,
) -> None:
    """Fail closed on exact conversation overlap across every supplied split."""
    partitions = {
        "train": {_conversation_fingerprint(record) for record in train_records},
        "validation": {
            _conversation_fingerprint(record) for record in validation_records
        },
    }
    if test_records is not None:
        partitions["test"] = {
            _conversation_fingerprint(record) for record in test_records
        }

    names = list(partitions)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            overlap = partitions[left_name] & partitions[right_name]
            if overlap:
                raise ValueError(
                    f"dataset leakage detected: {len(overlap)} exact conversation(s) "
                    f"appear in both {left_name} and {right_name} splits"
                )


def _get_training_chat_template(tokenizer: ChatTokenizer) -> str:
    """Add Transformers generation markers around Qwen assistant message blocks."""
    template = tokenizer.chat_template
    if isinstance(template, dict):
        template = template.get("default")
    if not isinstance(template, str) or not template:
        raise ValueError("tokenizer must provide a single default chat template")

    assistant_marker = '{%- elif message.role == "assistant" %}'
    tool_marker = '{%- elif message.role == "tool" %}'
    if template.count(assistant_marker) != 1 or template.count(tool_marker) != 1:
        raise ValueError(
            "unsupported chat template: expected one Qwen assistant branch and one tool branch"
        )
    assistant_start = template.index(assistant_marker)
    tool_start = template.index(tool_marker)
    if assistant_start >= tool_start:
        raise ValueError("unsupported chat template: assistant branch is out of order")

    # Jinja generation blocks preserve the rendered text while exposing token spans
    # to Transformers' return_assistant_tokens_mask implementation.
    branch_start = assistant_start + len(assistant_marker)
    return (
        template[:branch_start]
        + "{% generation %}"
        + template[branch_start:tool_start]
        + "{% endgeneration %}"
        + template[tool_start:]
    )


def _to_flat_list(value: Any, *, field: str, record_index: int) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list):
        raise ValueError(f"record {record_index}: chat template returned invalid {field}")
    if value and isinstance(value[0], list):
        if len(value) != 1:
            raise ValueError(f"record {record_index}: unexpected batch size for {field}")
        value = value[0]
    if any(type(item) is not int for item in value):
        raise ValueError(f"record {record_index}: chat template returned invalid {field}")
    return value


def encode_conversations(
    records: list[dict[str, Any]],
    tokenizer: ChatTokenizer,
    *,
    max_length: int,
) -> list[dict[str, list[int]]]:
    """Render chats and mask system/user tokens from the SFT loss."""
    if max_length < 8:
        raise ValueError("max_length must be at least 8 tokens")
    training_template = _get_training_chat_template(tokenizer)
    encoded: list[dict[str, list[int]]] = []
    for index, record in enumerate(records, start=1):
        messages = record.get("messages")
        if not isinstance(messages, list):
            raise ValueError(f"record {index}: messages must be a list")
        rendered_messages = [
            {"role": message["role"], "content": message["content"]}
            for message in messages
        ]
        result = tokenizer.apply_chat_template(
            rendered_messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_assistant_tokens_mask=True,
            chat_template=training_template,
        )
        # Transformers may return BatchFeature/UserDict-like mappings, not dict.
        if not isinstance(result, Mapping):
            raise ValueError(
                f"record {index}: tokenizer did not return assistant token metadata"
            )
        token_ids = _to_flat_list(result.get("input_ids"), field="input_ids", record_index=index)
        assistant_mask = _to_flat_list(
            result.get("assistant_masks"),
            field="assistant_masks",
            record_index=index,
        )
        if not token_ids:
            raise ValueError(f"record {index}: chat template produced no tokens")
        if len(token_ids) != len(assistant_mask):
            raise ValueError(f"record {index}: assistant mask length does not match input_ids")
        if any(token < 0 for token in token_ids):
            raise ValueError(f"record {index}: input_ids must contain non-negative integers")
        if any(mask not in (0, 1) for mask in assistant_mask):
            raise ValueError(f"record {index}: assistant mask values must be 0 or 1")

        if len(token_ids) > max_length:
            raise ValueError(
                f"record {index}: encoded conversation has {len(token_ids)} tokens, "
                f"exceeding max_length={max_length}; refusing silent truncation"
            )
        if len(token_ids) < 2:
            raise ValueError(f"record {index}: fewer than two tokens")
        if not any(assistant_mask):
            raise ValueError(
                f"record {index}: no assistant tokens found; check the chat template markers"
            )
        labels = [
            token if is_assistant else -100
            for token, is_assistant in zip(token_ids, assistant_mask, strict=True)
        ]
        encoded.append({"input_ids": token_ids, "labels": labels})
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
