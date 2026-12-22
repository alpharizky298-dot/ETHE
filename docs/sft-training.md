# ETHE supervised fine-tuning (SFT)

This is the first text-only LoRA training baseline. It uses the selected foundation
model's own chat template and keeps the base model frozen through PEFT adapters.

## Important gates

- Pin `model.revision` to an immutable Hugging Face commit before training. The
  checked-in example intentionally uses `null`, and the trainer refuses to start.
- Verify the model card, license, tokenizer/chat template, Transformers version,
  architecture support, and available GPU memory before a real run.
- Use only approved datasets with reviewed source terms and privacy checks.
- The current baseline supervises all rendered tokens, including user/system
  tokens. Assistant-only loss masking is not implemented yet.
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
Loss is calculated over the complete chat-template sequence. Evaluation is
validation-loss based only, not a quality benchmark. Review generation behavior
against the untouched base model before describing the adapter as useful.
