"""Readers for plain text, JSONL, and CSV datasets."""

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ethe.data.records import TextRecord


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
    source = item.get("source", source_name)
    license_name = item.get("license", "unspecified")
    record_id = item.get("id")
    if not isinstance(source, str) or not isinstance(license_name, str):
        raise ValueError(f"{prefix}: source and license must be strings")
    if record_id is not None and not isinstance(record_id, str):
        raise ValueError(f"{prefix}: id must be a string when provided")
    return TextRecord(
        text=text,
        source=source.strip() or source_name,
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
    suffix = input_path.suffix.lower()
    source_name = input_path.name

    if suffix == ".txt":
        with input_path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                yield TextRecord(text=line, source=source_name)
        return

    if suffix == ".jsonl":
        with input_path.open("r", encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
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
        with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or text_column not in reader.fieldnames:
                raise ValueError(f"{source_name}: CSV must contain a '{text_column}' column")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError(f"{source_name}: CSV contains duplicate column names")
            for line_number, item in enumerate(reader, start=2):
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
