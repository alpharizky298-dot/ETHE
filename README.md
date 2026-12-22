# ETHE

**ETHE** is an open-source research project for learning how to build, train, evaluate, and improve language models from first principles.

> **Project status:** early research foundation (v0.1.0). The repository is being rebuilt as a modular research codebase. No production-ready assistant or competitive general-purpose model is claimed.

## Project goals

- Develop an independently implemented decoder-only language model.
- Build a transparent, documented data and tokenizer pipeline.
- Make training reproducible, resumable, and resource-aware.
- Evaluate models on held-out data and clearly documented benchmarks.
- Keep the project accessible for experimentation on cloud notebooks and local environments.

## Architecture

```text
ETHE/
├── ethe/
│   ├── config/           # Validated YAML configuration
│   ├── data/             # Dataset readers, cleaning, deduplication, splits
│   └── utils/            # Shared utilities
├── configs/              # Model, data, and training configurations
├── data/                 # Dataset workspace; large/private data is not committed
├── scripts/              # Reproducible command-line entry points
├── tests/                # Automated tests
├── docs/                 # Technical documentation and roadmap
└── .github/workflows/    # Continuous integration
```

See [docs/architecture.md](docs/architecture.md), [docs/dataset.md](docs/dataset.md), and [docs/roadmap.md](docs/roadmap.md).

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

Run quality checks:

```bash
ruff check .
pytest
```

## Prepare a dataset

The preparation pipeline accepts TXT, JSONL, and CSV files:

```bash
python scripts/prepare_data.py \
  --input data/raw/corpus.jsonl \
  --output-dir data/processed \
  --seed 42
```

It writes train, validation, and test JSONL files plus a manifest. See [docs/dataset.md](docs/dataset.md) for input schemas, provenance requirements, and limitations.

For PyTorch installation on a specific CPU/CUDA platform, use the official selector at https://pytorch.org/get-started/locally/.

## Development principles

1. **Modularity:** separate data, tokenization, model, training, evaluation, and inference.
2. **Reproducibility:** record configuration, software versions, and random seeds.
3. **Testing:** add tests for every important component and regression.
4. **Data responsibility:** document source, license, provenance, and filtering decisions.
5. **Resource awareness:** define training budgets, save checkpoints, and avoid unbounded jobs.
6. **Honest evaluation:** report dataset scope and limitations alongside metrics.

## Data and model artifacts

Do not commit raw datasets, credentials, checkpoints, or large generated artifacts to Git. Store them in an appropriate data/model storage location and track metadata, hashes, licenses, and experiment configuration in the repository.

Only use data whose terms permit the intended processing and training. Remove private or confidential information and review samples before training. Dataset metadata is not a substitute for checking the original license.

## Roadmap

The milestones are repository foundation, configuration, dataset pipeline, tokenizer, Transformer components, language model, training engine, evaluation, and inference. A milestone is considered complete only after its tests and documentation pass.

## License

See [LICENSE](LICENSE).
