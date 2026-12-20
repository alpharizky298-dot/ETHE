"""Deterministic, leakage-aware corpus preparation for ETHE v0.7.

Input: UTF-8 text records separated by one or more blank lines.
Output: JSONL files under data/processed/{train,validation,test}.jsonl.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

SPLIT_RATIOS = {"train": 0.80, "validation": 0.10, "test": 0.10}


def normalize_record(record):
    record = unicodedata.normalize("NFKC", record)
    return re.sub(r"\s+", " ", record).strip()


def load_records(path):
    text = Path(path).read_text(encoding="utf-8")
    records = []
    seen = set()
    duplicates = 0
    for raw in re.split(r"\n\s*\n", text):
        record = normalize_record(raw)
        if not record:
            continue
        fingerprint = hashlib.sha256(record.casefold().encode("utf-8")).hexdigest()
        if fingerprint in seen:
            duplicates += 1
            continue
        seen.add(fingerprint)
        records.append({"text": record, "id": fingerprint})
    if len(records) < 3:
        raise ValueError("Minimal tiga record unik diperlukan untuk train/validation/test.")
    return records, duplicates


def assign_split(record):
    # Stable across machines and Python versions; avoids random-seed drift.
    bucket = int(record["id"][:8], 16) / 0xFFFFFFFF
    if bucket < SPLIT_RATIOS["train"]:
        return "train"
    if bucket < SPLIT_RATIOS["train"] + SPLIT_RATIOS["validation"]:
        return "validation"
    return "test"


def prepare_dataset(source, output_dir):
    records, duplicates = load_records(source)
    splits = {name: [] for name in SPLIT_RATIOS}
    for record in records:
        splits[assign_split(record)].append(record)

    # Tiny corpora can hash into the same bucket. Fail explicitly rather than
    # silently evaluating on training data or producing an empty split.
    empty = [name for name, items in splits.items() if not items]
    if empty:
        raise ValueError(
            "Split kosong: " + ", ".join(empty)
            + ". Tambahkan lebih banyak record unik sebelum training."
        )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        target = output / f"{name}.jsonl"
        temporary = target.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        temporary.replace(target)

    return {
        "records_unique": len(records),
        "duplicates_removed": duplicates,
        "splits": {name: len(items) for name, items in splits.items()},
        "output_dir": str(output),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/dataset.txt")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()
    report = prepare_dataset(args.input, args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
