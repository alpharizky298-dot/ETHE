# ETHE supervised fine-tuning (SFT)

This is the first text-only LoRA training baseline. It uses the selected foundation
model's own chat template and keeps the base model frozen through PEFT adapters.

## Important gates

- The checked-in model configuration pins the Qwen3.5 model to an immutable
  Hugging Face commit. Keep this pin synchronized between model and training configs.
- Verify the model card, license, tokenizer/chat template, Transformers version,
  architecture support, and available GPU memory before a real run.
- Use only approved datasets with reviewed source terms and privacy checks. A shared fail-closed provenance validator is used by both preparation and SFT ingestion. It rejects absent, non-string, blank, and common placeholder source/license values (including `N/A`, `TBD`, `not provided`, and `unknown`), plus incomplete review markers such as `REVIEW_REQUIRED`, `UNREVIEWED`, `PENDING_REVIEW`, and `NEEDS_REVIEW`. The SFT reader independently enforces these checks even when a dataset bypasses the preparation command. Metadata labels are not legal verification; human source-term review is still required.
- Source provenance must be supplied explicitly; the preparation pipeline never substitutes the input filename for a missing source.
- JSONL readers reject duplicate object keys to avoid ambiguous provenance or message fields.
- Exact duplicate conversations are removed only when source and license metadata match. Conflicting provenance stops preparation for manual review.
- Dataset preparation refuses to overwrite existing split or manifest files. Use a new output directory for each preparation run.
- Split ratios must be finite values strictly between zero and one, sum to one, and produce non-empty train, validation, and test splits.
- Assistant-only loss masking is implemented for the supported Qwen chat-template
  structure. The trainer wraps the assistant branch in Jinja generation markers,
  then uses Transformers' `assistant_masks` to set user/system labels to `-100`.
  Unsupported or changed template structures fail closed instead of silently
  training on the wrong tokens.
- This is text-only. Multimodal examples, packing, QLoRA, distributed training,
  and automatic memory estimation are not supported.
- Training is not run by CI. Checkpoints and outputs are ignored by Git.

## Install

Install a PyTorch build compatible with the selected runtime, then:

```bash
python -m pip install -e ".[dev]"
python -m pip install -r requirements-training.txt
```

## Prepare data

Use the Stage 4 preparation command to produce `train.jsonl`,
`validation.jsonl`, and `test.jsonl`. Keep the test split untouched during
training and model selection.

## Validate without downloading weights

```bash
python scripts/train_sft.py --config configs/training/sft-lora.yaml --dry-run
```

A dry run validates the pinned model setting and dataset files without importing
the training stack or downloading model weights.

## Start training

After reviewing the model revision and runtime:

```bash
python scripts/train_sft.py --config configs/training/sft-lora.yaml
```

Resume from a Trainer checkpoint:

```bash
python scripts/train_sft.py \
  --config configs/training/sft-lora.yaml \
  --resume-from-checkpoint runs/ethe-sft-lora/checkpoint-100
```

The output directory contains an experiment manifest with dataset hashes,
Trainer checkpoints, a final adapter, and metrics. Store artifacts in durable
external storage when using an ephemeral Colab runtime.

## Current limitations

The formatter truncates sequences to `max_length`; it does not pack examples.
Assistant message tokens (including their message boundary tokens) contribute to
loss; system/user tokens are masked with `-100`. This is a text-only path, not a
multimodal training pipeline. Evaluation is validation-loss based only, not a
quality benchmark. Review generation behavior against the untouched base model
before describing the adapter as useful.

## Verify the real model and LoRA path

After installing the training dependencies, first run the Qwen generation
smoke test and tokenizer SFT verification described in
`docs/model-integration.md`. Then run the one-batch LoRA integration check:

```bash
python scripts/smoke_test_lora.py
```

This requires a CUDA GPU and performs exactly one optimizer update using a
small synthetic conversation. It verifies the training path and adapter save;
it is not a substitute for reviewing a real dataset or evaluating model quality.
