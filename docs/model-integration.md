# Qwen3.5 foundation-model integration

ETHE's foundation model is `Qwen/Qwen3.5-2B-Base`, pinned for reproducible
loads and training to Hugging Face commit
`b1485b2fa6dfa1287294f269f5fb618e03d52d7c`.

The Base checkpoint is a pretrained-only foundation model intended for
fine-tuning and research. ETHE does not claim ownership of Qwen's pretrained
weights or architecture. ETHE's contributions are its data curation,
fine-tuning configuration and adapters, evaluation, inference integration,
and release process.

## Architecture and loader contract

The upstream model configuration declares architecture
`Qwen3_5ForConditionalGeneration`, and the model card exposes
`AutoModelForMultimodalLM` plus `AutoProcessor`. Both ETHE's shared loader
and SFT training entry point use that same Auto class. This avoids the previous
split where inference/loading used `AutoModelForImageTextToText` while
training used `AutoModelForMultimodalLM`.

ETHE currently trains text-only conversations. The checkpoint itself has a
vision encoder and is multimodal, but the current SFT data path accepts text
message content only. Image/video SFT is not implemented.

## Install

Install the lightweight project dependencies first:

```bash
pip install -e ".[dev]"
```

For model loading and training, install the optional dependencies. On GPU
systems, select the appropriate PyTorch build first using the official PyTorch
installation selector, then install the remaining packages:

```bash
pip install -e ".[training]"
```

The ETHE training extra pins Transformers to `5.27.0` rather than following
the moving upstream `main` branch. PyTorch should be installed using the
build appropriate for the runtime before installing the optional extra.

## Load the foundation model

```python
from ethe.models import FoundationModelSpec, load_foundation_model

spec = FoundationModelSpec(
    model_id="Qwen/Qwen3.5-2B-Base",
    revision="b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
)
model, processor = load_foundation_model(spec)
```

The first load downloads several gigabytes of model files and requires
substantial memory. Use a suitable Colab GPU runtime for initial experiments.
Do not attempt full model training on a phone.

To use a local cache without network access:

```python
model, processor = load_foundation_model(spec, local_files_only=True)
```

## Real model smoke test

Run this after installing the training dependencies in a Colab GPU runtime or
another machine with enough memory. It downloads the pinned model snapshot on
the first run and performs a short deterministic text-generation pass:

```bash
python scripts/smoke_test_qwen.py
```

Useful options:

```bash
python scripts/smoke_test_qwen.py --max-new-tokens 64
python scripts/smoke_test_qwen.py --local-files-only
```

A successful run prints `QWEN3.5 SMOKE TEST: PASS`, the loaded model class,
device, and generated response. This is a real weight-loading and inference
check; the regular GitHub CI intentionally does not download multi-gigabyte
model weights or require a GPU.

## Reproducibility and safety gates

- The model ID and immutable revision are pinned in both model and SFT configs.
- `trust_remote_code` is disabled by default.
- Model loading remains lazy; ordinary CI tests do not download model weights.
- The current SFT pipeline is text-only and must not be described as multimodal training.
- Verify the upstream Apache-2.0 license and its terms again before each release.
- Keep base weights, ETHE adapters, and ETHE datasets clearly attributed and separate.
- A successful unit-test run does not prove that the full model can be downloaded,
  loaded, or trained on a particular GPU runtime.

## Verify the real SFT tokenizer

Before starting LoRA training, verify that the pinned Qwen3.5 tokenizer applies
assistant-only loss masking correctly. This downloads the processor/tokenizer,
but does not download model weights or start training:

```bash
python scripts/verify_sft_tokenizer.py
```

To verify using only files already cached locally:

```bash
python scripts/verify_sft_tokenizer.py --local-files-only
```

The check must print `ETHE QWEN3.5 TOKENIZER SFT CHECK: PASS`. It also confirms
that the supervised token sequence decodes to the exact synthetic assistant
target. Do not start a real training run if this check fails.

## One-batch LoRA integration test

After the tokenizer check and model smoke test pass, run one real optimizer
step on a Colab GPU. By default this uses one small synthetic conversation,
so it validates JSONL-independent model/LoRA/forward/backward/checkpoint
plumbing without pretending that a production dataset has been trained:

```bash
python scripts/smoke_test_lora.py
```

To test a prepared JSONL dataset instead:

```bash
python scripts/smoke_test_lora.py --dataset data/processed/instructions/train.jsonl
```

The script requires CUDA, checks that loss and LoRA gradients are finite and
non-zero, performs exactly one optimizer step, saves an adapter checkpoint
and a JSON report under `runs/ethe-lora-smoke-test/`. It does not run the
200-step training profile. Keep datasets, adapter weights, and run outputs
out of Git. A successful synthetic test validates the training path, not
dataset quality or model capability.
