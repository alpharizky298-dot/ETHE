# Dataset Pipeline

ETHE's first dataset pipeline supports plain text, JSON Lines (JSONL), and CSV inputs.

## Input formats

- TXT: one sample per non-empty line. Source is set to the input filename and license is marked unspecified.
- JSONL: one JSON object per line. Required field: text. Optional fields: source, license, and id.
- CSV: requires a header and a text column (default: text). Optional metadata columns: source, license, and id.

The reader does not execute input content. Malformed rows and unsupported file extensions produce explicit errors.

## Run preparation

    python scripts/prepare_data.py --input data/raw/corpus.jsonl --output-dir data/processed --train-ratio 0.8 --validation-ratio 0.1 --test-ratio 0.1 --seed 42

To reject records without explicit license metadata, add --require-license. This checks only that a metadata value is present; it does not verify legal terms or grant permission to train on the source.

## Processing sequence

1. Read records as UTF-8 (a UTF-8 BOM is accepted).
2. Normalize Unicode to NFC and collapse whitespace.
3. Remove empty records.
4. Remove exact duplicate text using SHA-256 fingerprints.
5. Shuffle using a local seeded random generator.
6. Write non-empty train, validation, and test partitions.
7. Write a manifest containing counts, split ratios, seed, and a license caveat.

Deduplication occurs before splitting, preventing exact duplicates from leaking across partitions. The first occurrence of a text is retained, including its provenance metadata.

## Outputs

The output directory contains train.jsonl, validation.jsonl, test.jsonl, and manifest.json.

Each JSONL record retains text, source, and license, plus record_id when supplied.

## Current limitations

This initial implementation loads the input dataset into memory. It performs exact-text deduplication, not semantic or near-duplicate detection. It does not download datasets, crawl websites, remove personal information automatically, or validate license claims. Review sources, permissions, privacy, and samples before training. For very large corpora, a later milestone will add streaming/sharded processing.
