# ETHE Dataset Builder

This tool turns locally supplied, license-reviewed text sources into a
normalized corpus and an auditable provenance manifest. It does not scrape,
crawl, or download external websites.

## 1. Prepare source files

Put source files in a private working directory (for example,
`data/sources/`). Supported formats:

- TXT: paragraphs separated by blank lines.
- JSONL: one JSON object per line with a string `text` field.
- CSV: a header row and a configurable text column.

Do not commit large raw datasets or private source files to the repository.

## 2. Describe every source

Copy `data/sources.example.json` to `data/sources.json` and replace all
example metadata. Every source requires:

- `name`: dataset or collection name;
- `path`: local file path relative to the config file;
- `url`: official dataset/source page;
- `license`: exact license identifier/version or documented terms;
- `language`: `id`, `en`, another declared code, or `auto`;
- `domain`: e.g. mathematics, science, programming, education;
- `format`: `txt`, `jsonl`, or `csv`.

For JSONL/CSV, optionally set `text_field` (default: `text`).

A metadata entry is not proof that the source license permits model training.
Check the original terms, attribution, share-alike, redistribution, and
commercial-use conditions yourself before including a source.

## 3. Build the corpus

From the repository root:

```bash
python -m training.dataset_builder --config data/sources.json --output-dir data/built
```

Optional quality bounds:

```bash
python -m training.dataset_builder --config data/sources.json --output-dir data/built --min-chars 40 --max-chars 20000
```

The builder normalizes Unicode/whitespace, strips simple HTML tags, rejects
very short/long records, heuristically rejects records containing email/phone
patterns, and removes exact normalized duplicates. It reports language and
domain counts.

## 4. Inspect outputs

- `data/built/dataset.txt`: blank-line-separated corpus for the existing
  deterministic split pipeline.
- `data/built/dataset_manifest.json`: dataset/source hashes, source/license
  metadata, per-record provenance, language/domain counts, and rejection
  counts.

Review samples and the manifest. Heuristic contact filtering is not a
privacy guarantee; inspect for names, addresses, credentials, confidential
material, and other personal data before training.

## 5. Split for training

```bash
python -m training.data_pipeline --input data/built/dataset.txt --output-dir data/processed
```

Only after verifying provenance, quality, and non-empty train/validation/test
splits should the prepared corpus be used by the ETHE training runner.

## Limitations

Language detection is intentionally lightweight and is only a rough indicator.
The builder records license metadata but does not legally validate it. It
does not guarantee factual quality, remove all personal information, or
perform comprehensive safety/content moderation.
