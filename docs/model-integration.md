# Qwen3.5 foundation-model integration

ETHE's current foundation-model candidate is `Qwen/Qwen3.5-2B-Base`.

The Base checkpoint is a pretrained foundation model intended for fine-tuning and
research. ETHE does not claim ownership of Qwen's pretrained weights or architecture.
ETHE's contributions are its data curation, fine-tuning configuration and adapters,
evaluation, inference integration, and release process.

## Why the Base checkpoint?

The Base checkpoint is the pretrained-only variant and is intended for downstream
fine-tuning. The Qwen3.5 model card describes it as an image-text-to-text model with
a vision encoder. The loader therefore uses `AutoProcessor` and
`AutoModelForImageTextToText`, rather than assuming a text-only tokenizer/model pair.

## Install

Install the lightweight project dependencies first:

```bash
pip install -e ".[dev]"
```

For model loading and training, install the optional dependencies. On GPU systems,
select the appropriate PyTorch build first using the official PyTorch installation
selector, then install the remaining packages:

```bash
pip install -e ".[training]" --no-deps
pip install "transformers @ git+https://github.com/huggingface/transformers.git@main"
pip install accelerate peft pillow torchvision
```

Alternatively, review `requirements-training.txt` and install its packages after
choosing the correct PyTorch build. The latest Transformers implementation is
currently required by the Qwen3.5 model card. Since the upstream `main` branch moves,
a specific Transformers commit must be pinned and tested before a reproducible ETHE
training release.

## Load the foundation model

```python
from ethe.models import load_foundation_model

model, processor = load_foundation_model()
```

The first load downloads model files and can require several gigabytes of storage
and accelerator memory. Use a Colab GPU runtime for initial experiments. Do not
attempt full model training on a phone.

To use a local cache without network access:

```python
model, processor = load_foundation_model(local_files_only=True)
```

## Reproducibility and safety gates

- The default model ID is a candidate; pin a reviewed immutable model revision
  before training or publishing an artifact.
- `trust_remote_code` is disabled by default.
- Model loading is lazy; CI tests do not download model weights.
- Verify the upstream model license and its terms again before each release.
- Keep base weights, ETHE adapters, and ETHE datasets clearly attributed and separate.
- The current integration is a loading foundation, not a completed fine-tuning pipeline.
