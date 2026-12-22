# ETHE

**ETHE** is an open-source research project focused on adapting, evaluating, and understanding language models.

> **Project strategy:** Hybrid. The primary path adapts an existing open-weight foundation model with ETHE-curated data and parameter-efficient fine-tuning. A separate research track explores implementing language models from scratch.

> **Project status:** early research foundation. ETHE is not yet a production-ready assistant and does not claim capabilities that have not been evaluated.

## Goals

- Build a useful general-purpose conversational model through transparent adaptation.
- Curate and document datasets with provenance and licensing review.
- Fine-tune a foundation model using SFT and LoRA/QLoRA adapters.
- Evaluate instruction following, QA, reasoning, writing, coding, and Indonesian/English.
- Preserve a separate from-scratch research path for learning and architectural experimentation.

## Model strategy

The initial foundation candidate is `Qwen/Qwen3.5-2B-Base`. It will be adopted only after verifying its model card, license, exact revision, tokenizer/chat-template behavior, library compatibility, and hardware requirements.

ETHE's own contributions are the dataset pipeline, instruction formatting, fine-tuning configuration, trained adapter, evaluation suite, inference integration, and experiment documentation. The base model and tokenizer remain attributed to their original publisher.

See [docs/architecture.md](docs/architecture.md) and [docs/model-strategy.md](docs/model-strategy.md).

## Architecture

```text
Approved datasets
      |
      v
ETHE data preparation
      |
      v
Conversation formatting + leakage checks
      |
      +---- Qwen base model + tokenizer
      |               |
      |               v
      |         SFT with LoRA/QLoRA
      |               |
      |               v
      |         ETHE adapter
      |               |
      +------- Evaluation
                      |
                      v
              ETHE inference
                      |
                      v
                Model release
```

## Repository structure

```text
ETHE/
├── ethe/
│   ├── config/       # Validated configuration
│   ├── data/         # Readers, conversation schema, cleaning, deduplication, splits
│   ├── models/       # Planned: base-model integration
│   ├── training/     # Planned: SFT and adapter training
│   ├── evaluation/   # Planned: benchmarks and regression checks
│   └── inference/   # Planned: model and adapter inference
├── configs/
├── data/             # Local dataset workspace; no raw corpora committed
├── scripts/
├── tests/
├── docs/
└── .github/workflows/
```

Planned directories will be added when their milestones are implemented.

## Quick start

Python 3.10 or newer is required.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\\Scripts\\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Run checks:

```bash
ruff check .
pytest
```

## Dataset preparation

The current data pipeline accepts TXT, JSONL, and CSV inputs:

```bash
python scripts/prepare_data.py \
  --input data/raw/corpus.jsonl \
  --output-dir data/processed \
  --seed 42
```

See [docs/dataset.md](docs/dataset.md) for the text corpus pipeline and [docs/instruction-dataset.md](docs/instruction-dataset.md) for the SFT conversation schema and preparation CLI. License metadata must be reviewed against original source terms; a non-empty license field is not legal verification.

## Development principles

1. **Transparent attribution:** identify the foundation model and its license.
2. **Reproducibility:** version configs, seeds, package versions, and experiment manifests.
3. **Data responsibility:** review provenance, permissions, privacy, and leakage.
4. **Resource limits:** use bounded runs and resumable checkpoints.
5. **Honest evaluation:** compare against the unmodified base model and report limitations.
6. **Modularity:** keep data, models, training, evaluation, and inference separate.

Do not commit raw datasets, credentials, checkpoints, adapters, or other large artifacts to Git. Use suitable external storage and keep manifests/hashes in the repository.

## Roadmap

See [docs/roadmap.md](docs/roadmap.md) for milestones and release gates.

## License

See [LICENSE](LICENSE).
