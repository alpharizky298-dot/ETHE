"""Validated conversation records and deterministic SFT dataset preparation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ethe.data.atomic_io import atomic_write, atomic_write_text
from ethe.data.provenance import (
    is_explicit_source,
    is_placeholder_metadata,
    license_requires_review,
)
from ethe.data.splitting import split_records
from ethe.data.sensitive_data import require_clean_report, scan_text_items

_ALLOWED_ROLES = {"system", "user", "assistant"}
MAX_DATASET_BYTES = 128 * 1024 * 1024
MAX_RECORD_BYTES = 512 * 1024
MAX_RECORDS = 250_000
MAX_MESSAGES_PER_CONVERSATION = 128
MAX_MESSAGE_CHARS = 131_072



def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects instead of silently accepting the last key."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True)
class Message:
    """One message in a supervised conversation."""

    role: str
    content: str


@dataclass(frozen=True)
class Conversation:
    """A conversation plus source and licensing provenance."""

    messages: tuple[Message, ...]
    source: str = "unknown"
    license: str = "unspecified"
    conversation_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the canonical JSONL representation."""
        result: dict[str, Any] = {
            "messages": [asdict(message) for message in self.messages],
            "source": self.source,
            "license": self.license,
        }
        if self.conversation_id is not None:
            result["id"] = self.conversation_id
        return result


def _parse_conversation(
    item: object, *, source_name: str, line_number: int
) -> Conversation:
    prefix = f"{source_name}:{line_number}"
    if not isinstance(item, dict):
        raise ValueError(f"{prefix}: each JSONL row must be an object")

    raw_messages = item.get("messages")
    if not isinstance(raw_messages, list) or len(raw_messages) < 2:
        raise ValueError(f"{prefix}: 'messages' must be a list with at least two messages")
    if len(raw_messages) > MAX_MESSAGES_PER_CONVERSATION:
        raise ValueError(f"{prefix}: message count exceeds {MAX_MESSAGES_PER_CONVERSATION}")

    messages: list[Message] = []
    for index, raw_message in enumerate(raw_messages, start=1):
        if not isinstance(raw_message, dict):
            raise ValueError(f"{prefix}: message {index} must be an object")
        role = raw_message.get("role")
        content = raw_message.get("content")
        if not isinstance(role, str) or role not in _ALLOWED_ROLES:
            raise ValueError(
                f"{prefix}: message {index} has unsupported role; "
                "allowed roles are system, user, assistant"
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{prefix}: message {index} content must be a non-empty string")
        if len(content) > MAX_MESSAGE_CHARS:
            raise ValueError(
                f"{prefix}: message {index} exceeds {MAX_MESSAGE_CHARS} characters"
            )
        messages.append(Message(role=role, content=content.strip()))

    if messages[0].role == "assistant":
        raise ValueError(f"{prefix}: a conversation cannot begin with assistant")
    if sum(message.role == "user" for message in messages) == 0:
        raise ValueError(f"{prefix}: conversation must contain a user message")
    if messages[-1].role != "assistant":
        raise ValueError(f"{prefix}: final message must be an assistant response")

    expected = "user"
    for index, message in enumerate(messages):
        if message.role == "system":
            if index != 0:
                raise ValueError(f"{prefix}: system message is only allowed at the beginning")
            continue
        if message.role != expected:
            raise ValueError(
                f"{prefix}: expected {expected} at message {index + 1}, got {message.role}"
            )
        expected = "assistant" if expected == "user" else "user"

    source = item.get("source")
    license_name = item.get("license", "unspecified")
    conversation_id = item.get("id")
    if not is_explicit_source(source):
        raise ValueError(f"{prefix}: explicit source provenance is required")
    if not isinstance(license_name, str) or not license_name.strip():
        raise ValueError(f"{prefix}: explicit license metadata is required")
    if conversation_id is not None and (
        not isinstance(conversation_id, str) or not conversation_id.strip()
    ):
        raise ValueError(f"{prefix}: id must be null or a non-empty string")

    return Conversation(
        messages=tuple(messages),
        source=source.strip(),
        license=license_name.strip(),
        conversation_id=conversation_id.strip() if conversation_id else None,
    )


def read_conversations(path: str | Path) -> list[Conversation]:
    """Read and validate conversation JSONL records."""
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"conversation dataset not found: {input_path}")
    if input_path.suffix.lower() != ".jsonl":
        raise ValueError("conversation datasets must use the .jsonl format")

    if input_path.stat().st_size > MAX_DATASET_BYTES:
        raise ValueError(f"dataset exceeds maximum size of {MAX_DATASET_BYTES} bytes")

    conversations: list[Conversation] = []
    with input_path.open("r", encoding="utf-8-sig") as handle:
        for line_number in range(1, MAX_RECORDS + 2):
            line = handle.readline(MAX_RECORD_BYTES + 2)
            if not line:
                break
            if len(line.encode("utf-8")) > MAX_RECORD_BYTES:
                raise ValueError(
                    f"{input_path.name}:{line_number}: record exceeds {MAX_RECORD_BYTES} bytes"
                )
            if not line.strip():
                continue
            if len(conversations) >= MAX_RECORDS:
                raise ValueError(f"dataset exceeds maximum of {MAX_RECORDS} records")
            try:
                item = json.loads(line, object_pairs_hook=_reject_duplicate_json_keys)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{input_path.name}:{line_number}: invalid JSON: {exc.msg}"
                ) from exc
            except ValueError as exc:
                raise ValueError(f"{input_path.name}:{line_number}: {exc}") from exc
            conversations.append(
                _parse_conversation(item, source_name=input_path.name, line_number=line_number)
            )
    return conversations


def _fingerprint(conversation: Conversation) -> str:
    canonical = [
        {"role": message.role, "content": message.content}
        for message in conversation.messages
    ]
    payload = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_jsonl(path: Path, conversations: list[Conversation]) -> None:
    def write_conversations(handle) -> None:
        for conversation in conversations:
            handle.write(
                json.dumps(conversation.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
            )

    atomic_write(path, write_conversations)


def prepare_conversation_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    require_license: bool = True,
) -> dict[str, Any]:
    """Validate, deduplicate, split, and write conversation JSONL plus a manifest."""
    input_file = Path(input_path)
    output_path = Path(output_dir)
    if input_file.resolve() == output_path.resolve():
        raise ValueError("output directory must not be the input file")

    output_files = [
        output_path / "train.jsonl",
        output_path / "validation.jsonl",
        output_path / "test.jsonl",
        output_path / "manifest.json",
    ]
    resolved_input = input_file.resolve()
    if resolved_input in {target.resolve() for target in output_files}:
        raise ValueError("output files must not overwrite the input dataset")
    existing_outputs = [
        target for target in output_files if target.exists() or target.is_symlink()
    ]
    if existing_outputs:
        names = ", ".join(str(target) for target in existing_outputs)
        raise FileExistsError(
            f"refusing to overwrite existing dataset outputs: {names}; "
            "choose a new output directory"
        )

    if not input_file.is_file():
        raise FileNotFoundError(f"conversation dataset not found: {input_file}")

    records = read_conversations(input_file)
    sensitive_report = scan_text_items(
        (
            f"conversation[{conversation_index:06d}].message[{message_index:03d}]",
            message.content,
        )
        for conversation_index, conversation in enumerate(records, start=1)
        for message_index, message in enumerate(conversation.messages, start=1)
    )
    require_clean_report(sensitive_report)
    seen: dict[str, Conversation] = {}
    unique: list[Conversation] = []
    duplicates = 0
    for record in records:
        fingerprint = _fingerprint(record)
        previous = seen.get(fingerprint)
        if previous is not None:
            if (previous.source, previous.license) != (record.source, record.license):
                raise ValueError(
                    "duplicate conversation has conflicting provenance: "
                    f"source/license {previous.source!r}/{previous.license!r} "
                    f"versus {record.source!r}/{record.license!r}; "
                    "resolve the source and license metadata before deduplication"
                )
            duplicates += 1
            continue
        seen[fingerprint] = record
        unique.append(record)

    missing_license = sum(
        is_placeholder_metadata(record.license) for record in unique
    )
    unreviewed_license = sum(
        license_requires_review(record.license) for record in unique
    )
    if require_license and missing_license:
        raise ValueError(
            f"{missing_license} conversations have no explicit license metadata; "
            "review source terms before preparing training data"
        )
    if unreviewed_license:
        raise ValueError(
            f"{unreviewed_license} conversations have unreviewed license metadata; "
            "complete and document source review before preparing training data"
        )

    train, validation, test = split_records(
        unique,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    split_fingerprints = {
        name: {_fingerprint(record) for record in partition}
        for name, partition in (
            ("train", train),
            ("validation", validation),
            ("test", test),
        )
    }
    if (
        split_fingerprints["train"] & split_fingerprints["validation"]
        or split_fingerprints["train"] & split_fingerprints["test"]
        or split_fingerprints["validation"] & split_fingerprints["test"]
    ):
        raise RuntimeError("conversation leakage detected between dataset splits")

    output_files = [
        output_path / "train.jsonl",
        output_path / "validation.jsonl",
        output_path / "test.jsonl",
        output_path / "manifest.json",
    ]
    resolved_input = input_file.resolve()
    if resolved_input in {target.resolve() for target in output_files}:
        raise ValueError("output files must not overwrite the input dataset")
    existing_outputs = [
        target for target in output_files if target.exists() or target.is_symlink()
    ]
    if existing_outputs:
        names = ", ".join(str(target) for target in existing_outputs)
        raise FileExistsError(
            "refusing to overwrite existing dataset outputs: "
            f"{names}; choose a new output directory"
        )

    output_path.mkdir(parents=True, exist_ok=True)
    for name, partition in (
        ("train", train),
        ("validation", validation),
        ("test", test),
    ):
        _write_jsonl(output_path / f"{name}.jsonl", partition)

    license_counts = dict(sorted(Counter(record.license for record in unique).items()))
    source_counts = dict(sorted(Counter(record.source for record in unique).items()))
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "input_file": input_file.name,
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "validation": validation_ratio,
            "test": test_ratio,
        },
        "counts": {
            "raw": len(records),
            "duplicates_removed": duplicates,
            "unique": len(unique),
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "missing_license_metadata": missing_license,
        "unreviewed_license_metadata": unreviewed_license,
        "sensitive_data_scan": {
            "records_scanned": sensitive_report.records_scanned,
            "affected_records": sensitive_report.affected_records,
            "counts_by_category": sensitive_report.counts_by_category,
        },
        "license_counts": license_counts,
        "source_counts": source_counts,
        "fingerprint_algorithm": "sha256(canonical role/content messages)",
        "leakage_check": "exact conversation duplicates checked across splits",
        "limitations": [
            "License metadata is not legal verification; source terms require human review.",
            "Exact duplicate detection does not detect semantic or near-duplicate leakage.",
            "Privacy and personal-data review must be completed before training.",
            "This schema supports text conversations; multimodal payloads are not supported yet.",
        ],
    }
    atomic_write_text(
        output_path / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return manifest
