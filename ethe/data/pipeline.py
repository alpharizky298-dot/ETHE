"""End-to-end dataset preparation pipeline."""

import json
from pathlib import Path
from typing import Any

from ethe.data.atomic_io import atomic_write, atomic_write_text
from ethe.data.cleaning import clean_record
from ethe.data.deduplication import deduplicate_records
from ethe.data.provenance import is_placeholder_metadata, license_requires_review
from ethe.data.readers import read_records
from ethe.data.records import TextRecord
from ethe.data.sensitive_data import require_clean_report, scan_text_items
from ethe.data.splitting import split_records


def _write_jsonl(path: Path, records: list[TextRecord]) -> None:
    def write_records(handle) -> None:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    atomic_write(path, write_records)


def prepare_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    text_column: str = "text",
    require_license: bool = False,
) -> dict[str, Any]:
    """Read, clean, deduplicate, split, and write a dataset plus manifest."""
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
        raise FileNotFoundError(f"dataset file not found: {input_file}")

    raw_records = list(read_records(input_file, text_column=text_column))
    sensitive_report = scan_text_items(
        (f"record[{index:06d}]", record.text)
        for index, record in enumerate(raw_records, start=1)
    )
    require_clean_report(sensitive_report)
    cleaned: list[TextRecord] = []
    removed_empty = 0
    for record in raw_records:
        normalized = clean_record(record)
        if normalized is None:
            removed_empty += 1
        else:
            cleaned.append(normalized)

    unique, duplicate_count = deduplicate_records(cleaned)
    missing_license = sum(is_placeholder_metadata(record.license) for record in unique)
    unreviewed_license = sum(
        license_requires_review(record.license) for record in unique
    )
    if require_license and missing_license:
        raise ValueError(
            f"{missing_license} records have no explicit license; "
            "provide license metadata or disable --require-license"
        )
    if unreviewed_license:
        raise ValueError(
            f"{unreviewed_license} records have unreviewed license metadata; "
            "complete and document source review before preparing training data"
        )

    train, validation, test = split_records(
        unique,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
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

    output_path.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_path / "train.jsonl", train)
    _write_jsonl(output_path / "validation.jsonl", validation)
    _write_jsonl(output_path / "test.jsonl", test)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "input_file": input_file.name,
        "input_format": input_file.suffix.lower().lstrip("."),
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "validation": validation_ratio,
            "test": test_ratio,
        },
        "counts": {
            "raw": len(raw_records),
            "removed_empty": removed_empty,
            "removed_duplicates": duplicate_count,
            "unique": len(unique),
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "records_missing_license": missing_license,
        "records_with_unreviewed_license": unreviewed_license,
        "sensitive_data_scan": {
            "records_scanned": sensitive_report.records_scanned,
            "affected_records": sensitive_report.affected_records,
            "counts_by_category": sensitive_report.counts_by_category,
        },
        "license_note": (
            "Metadata is user-supplied and does not establish legal permission "
            "to use the source for model training."
        ),
    }
    atomic_write_text(
        output_path / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    return manifest
