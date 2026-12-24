"""Readers for plain text, JSONL, and CSV datasets."""

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ethe.data.records import TextRecord

MAX_DATASET_BYTES = 128 * 1024 * 1024
MAX_RECORD_BYTES = 512 * 1024
MAX_RECORDS = 250_000
MAX_TEXT_CHARS = 131_072


def _validate_input_size(path: Path) -> None:
    if path.stat().st_size > MAX_DATASET_BYTES:
        raise ValueError(f"dataset exceeds maximum size of {MAX_DATASET_BYTES} bytes")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects instead of silently keeping the last value."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _record_from_mapping(
    item: dict[str, object], *, text_column: str, source_name: str, line_number: int
) -> TextRecord:
    prefix = f"{source_name}:{line_number}"
    text = item.get(text_column)
    if not isinstance(text, str):
        raise ValueError(f"{prefix}: field '{text_column}' must contain a string")
    source = item.get("source", "unknown")
    license_name = item.get("license", "unspecified")
    record_id = item.get("id")
    if not isinstance(source, str) or not isinstance(license_name, str):
        raise ValueError(f"{prefix}: source and license must be strings")
    if record_id is not None and not isinstance(record_id, str):
        raise ValueError(f"{prefix}: id must be a string when provided")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"{prefix}: text exceeds maximum of {MAX_TEXT_CHARS} characters")
    return TextRecord(
        text=text,
        source=source.strip() or "unknown",
        license=license_name.strip() or "unspecified",
        record_id=record_id.strip() if record_id is not None else None,
    )


def read_records(path: str | Path, text_column: str = "text") -> Iterator[TextRecord]:
    """Yield records from TXT, JSONL, or CSV input files."""
    input_path = Path(path)
    if not input_path.is_file():
        raise FileNotFoundError(f"dataset file not found: {input_path}")
    if not isinstance(text_column, str) or not text_column.strip():
        raise ValueError("text_column must be a non-empty string")
    text_column = text_column.strip()
    _validate_input_size(input_path)
    suffix = input_path.suffix.lower()
    source_name = input_path.name

    if suffix == ".txt":
        with input_path.open("r", encoding="utf-8-sig") as handle:
            for line_number in range(1, MAX_RECORDS + 2):
                line = handle.readline(MAX_RECORD_BYTES + 2)
                if not line:
                    break
                if len(line.encode("utf-8")) > MAX_RECORD_BYTES:
                    raise ValueError(
                        f"{source_name}:{line_number}: "
                        f"record exceeds {MAX_RECORD_BYTES} bytes"
                    )
                if line_number > MAX_RECORDS:
                    raise ValueError(f"dataset exceeds maximum of {MAX_RECORDS} records")
                if len(line) > MAX_TEXT_CHARS:
                    raise ValueError(
                        f"{source_name}:{line_number}: "
                        f"text exceeds {MAX_TEXT_CHARS} characters"
                    )
                yield TextRecord(text=line, source="unknown")
        return

    if suffix == ".jsonl":
        with input_path.open("r", encoding="utf-8-sig") as handle:
            record_count = 0
            for line_number in range(1, MAX_RECORDS + 2):
                line = handle.readline(MAX_RECORD_BYTES + 2)
                if not line:
                    break
                if len(line.encode("utf-8")) > MAX_RECORD_BYTES:
                    raise ValueError(
                        f"{source_name}:{line_number}: "
                        f"record exceeds {MAX_RECORD_BYTES} bytes"
                    )
                if not line.strip():
                    continue
                record_count += 1
                if record_count > MAX_RECORDS:
                    raise ValueError(f"dataset exceeds maximum of {MAX_RECORDS} records")
                try:
                    item = json.loads(line, object_pairs_hook=_reject_duplicate_json_keys)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{source_name}:{line_number}: invalid JSON: {exc.msg}"
                    ) from exc
                except ValueError as exc:
                    raise ValueError(f"{source_name}:{line_number}: {exc}") from exc
                if not isinstance(item, dict):
                    raise ValueError(
                        f"{source_name}:{line_number}: each JSONL row must be an object"
                    )
                yield _record_from_mapping(
                    item,
                    text_column=text_column,
                    source_name=source_name,
                    line_number=line_number,
                )
        return

    if suffix == ".csv":
        csv.field_size_limit(MAX_RECORD_BYTES)
        with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or text_column not in reader.fieldnames:
                raise ValueError(f"{source_name}: CSV must contain a '{text_column}' column")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError(f"{source_name}: CSV contains duplicate column names")
            for line_number, item in enumerate(reader, start=2):
                if line_number - 1 > MAX_RECORDS:
                    raise ValueError(f"dataset exceeds maximum of {MAX_RECORDS} records")
                if None in item:
                    raise ValueError(f"{source_name}:{line_number}: CSV row has extra fields")
                yield _record_from_mapping(
                    item,
                    text_column=text_column,
                    source_name=source_name,
                    line_number=line_number,
                )
        return

    raise ValueError(f"unsupported dataset format '{suffix}'; use .txt, .jsonl, or .csv")
