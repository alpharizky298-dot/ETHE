# ETHE

**ETHE** is an open-source research project focused on adapting, evaluating, and understanding language models.

> **Strategy:** Hybrid. The primary path adapts an existing open-weight foundation model using reviewed ETHE datasets and parameter-efficient fine-tuning. A separate research track explores language models from scratch.

> **Status:** Early research foundation. ETHE is not a production-ready assistant and does not claim capabilities that have not been evaluated.

## Goals

- Build a general-purpose conversational model through transparent adaptation.
- Curate datasets with provenance, licensing, privacy, and leakage review.
- Fine-tune a foundation model using SFT and LoRA/QLoRA adapters.
- Evaluate instruction following, QA, reasoning, writing, coding, and Indonesian/English.
- Maintain a separate from-scratch research track.

## Model strategy

The initial foundation candidate is `Qwen/Qwen3.5-2B-Base`, subject to verification of its model card, license, immutable revision, tokenizer/chat template, library compatibility, and hardware requirements.

ETHE's contributions are its dataset pipeline, training configuration, adapter, evaluation suite, inference integration, and experiment documentation. The base model and tokenizer remain attributed to their original publisher.

See [model strategy](docs/model-strategy.md), [architecture](docs/architecture.md), and [SFT training](docs/sft-training.md).

## Repository structure

```text
ETHE/
├── ethe/
│   ├── config/       # Validated configuration
│   ├── data/         # Dataset preparation and validation
│   ├── models/       # Foundation-model integration
│   └── training/     # SFT and LoRA helpers
├── configs/          # Data and training configurations
├── data/             # Local datasets; no corpora committed
├── scripts/
├── tests/
└── docs/
```

## Quick start

Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
ruff check .
pytest
```

## Dataset sources and preparation

ETHE uses a mixed strategy: reviewed public dataset samples plus original,
human-reviewed ETHE examples. Public imports are bounded, revision-pinned, and
initially marked `REVIEW_REQUIRED`; the preparation pipeline refuses to create
training splits until source review is complete.

See [dataset source registry](docs/data-source-registry.md) and
[instruction dataset policy](docs/instruction-dataset.md). Do not commit downloaded
corpora, private data, checkpoints, adapters, or large model artifacts.

## Prepare instruction data

```bash
python scripts/prepare_conversations.py \
  --input data/raw/instructions.jsonl \
  --output-dir data/processed/instructions \
  --seed 42
```

Review [instruction dataset policy](docs/instruction-dataset.md). A license field is not legal verification; review original source terms and privacy before use.

## LoRA SFT

Install a PyTorch build appropriate for your runtime, then:

```bash
python -m pip install -r requirements-training.txt
python scripts/train_sft.py --config configs/training/sft-lora.yaml --dry-run
```

The model ID and immutable revision are pinned in the checked-in SFT config. Dry-run validates configuration and local data without downloading weights. Before real training, verify the model card, license, tokenizer behavior, dataset provenance, and GPU memory. The SFT formatter masks system/user tokens and calculates loss on assistant-message tokens using the supported Qwen chat-template structure. Read [docs/sft-training.md](docs/sft-training.md) before training.

## Development principles

1. Attribute the foundation model and respect its license.
2. Record configs, seeds, package versions, and dataset hashes.
3. Review data permissions, privacy, and leakage.
4. Use bounded runs and resumable checkpoints.
5. Compare against the untouched base model and report limitations.
6. Keep data, models, training, evaluation, and inference modular.

Do not commit raw datasets, credentials, checkpoints, adapters, or large model artifacts. Store them externally and keep reproducibility manifests in the repository.

## Roadmap

See [docs/roadmap.md](docs/roadmap.md).

## License

See [LICENSE](LICENSE).
