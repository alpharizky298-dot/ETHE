# Dataset Pipeline

ETHE's first dataset pipeline supports plain text, JSON Lines (JSONL), and CSV inputs.

## Input formats

- TXT: one sample per non-empty line. Source is marked `unknown` and license is marked `unspecified`; the filename is diagnostic context only and is never treated as provenance.
- JSONL: one JSON object per line. Required field: text. Optional fields: source, license, and id. Missing or blank source metadata becomes `unknown`, never the input filename. Duplicate JSON keys are rejected.
- CSV: requires a header and a text column (default: text). Optional metadata columns: source, license, and id. Missing or blank source metadata becomes `unknown`. Duplicate headers and rows with extra fields are rejected.

The reader does not execute input content. Malformed rows and unsupported file extensions produce explicit errors. IDs, when supplied, must be strings.

## Run preparation

    python scripts/prepare_data.py --input data/raw/corpus.jsonl --output-dir data/processed --train-ratio 0.8 --validation-ratio 0.1 --test-ratio 0.1 --seed 42

To reject records without explicit license metadata, add --require-license. Placeholder values are treated as missing. Incomplete review markers (for example, REVIEW_REQUIRED) are always rejected. These checks do not verify legal terms or grant permission to train on the source.

The pipeline refuses to overwrite any of its four expected output files. Choose a fresh output directory for each run.

## Processing sequence

1. Read records as UTF-8 (a UTF-8 BOM is accepted).
2. Normalize Unicode to NFC and collapse whitespace.
3. Remove empty records.
4. Remove exact duplicate text using SHA-256 fingerprints, but stop if duplicate text has conflicting source or license metadata.
5. Validate license metadata and reject incomplete review markers.
6. Shuffle using a local seeded random generator.
7. Write non-empty train, validation, and test partitions.
8. Write a manifest containing counts, split ratios, seed, and a license caveat.

Deduplication occurs before splitting, preventing exact duplicates from leaking across partitions. An exact duplicate is retained only when its source and license metadata match; conflicting provenance fails closed for manual review.

## Outputs

The output directory contains train.jsonl, validation.jsonl, test.jsonl, and manifest.json.

Each JSONL record retains text, source, and license, plus record_id when supplied.

## Current limitations

This initial implementation loads the input dataset into memory. It performs exact-text deduplication, not semantic or near-duplicate detection. It does not download datasets, crawl websites, remove personal information automatically, or validate license claims. Missing source metadata is never inferred from a filename. Review sources, permissions, privacy, and samples before training. For very large corpora, a later milestone will add streaming/sharded processing.
