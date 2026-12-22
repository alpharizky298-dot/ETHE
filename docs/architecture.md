# ETHE Architecture

ETHE follows a **hybrid, general-purpose language-model strategy**.

The primary development path adapts a suitable open-weight foundation model, while a separate research track preserves ETHE's long-term goal of implementing and studying language models from first principles.

## Primary model strategy

The initial foundation candidate is **Qwen/Qwen3.5-2B-Base**. It is a candidate, not a hard-coded dependency: before implementation is finalized, verify the exact model repository, model-card terms, supported Transformers version, tokenizer/chat-template behavior, and hardware compatibility.

The intended adaptation method is supervised fine-tuning (SFT) with parameter-efficient LoRA or QLoRA adapters. The foundation weights and tokenizer remain attributable to their original publisher. ETHE-owned work includes dataset curation, training configuration, adapters, evaluation, inference integration, and experiment records.

## High-level flow

```text
Approved source data
       |
       v
ETHE data pipeline
(read -> normalize -> deduplicate -> split -> manifest)
       |
       v
Instruction/conversation formatting
       |
       +------------------------------+
       |                              |
       v                              v
Qwen3.5 base + tokenizer       ETHE evaluation set
       |                              |
       v                              |
SFT with LoRA / QLoRA                 |
       |                              |
       v                              |
Versioned adapter                     |
       |                              |
       +------------+-----------------+
                    |
                    v
          Evaluation and review
                    |
                    v
         ETHE inference package
                    |
                    v
         Documented model release
```

## Module boundaries

- `ethe/config/`: validated configuration and experiment settings.
- `ethe/data/`: source readers, normalization, deduplication, deterministic splits, and manifests.
- `ethe/models/`: foundation-model loading and model adapters; future scratch implementations remain isolated.
- `ethe/training/`: SFT orchestration, LoRA/QLoRA setup, optimizer/scheduler integration, and checkpoint recovery.
- `ethe/evaluation/`: held-out evaluation, task metrics, regression checks, and result summaries.
- `ethe/inference/`: loading a base model with its adapter and exposing a stable generation interface.
- `scripts/`: reproducible CLI entry points.
- `configs/`: version-controlled model, data, training, and evaluation settings.
- `docs/`: architecture decisions, data provenance, experiment reports, and limitations.

These are target module boundaries; directories and implementations will be added incrementally as each milestone is built and tested.

## General-purpose scope

ETHE should be evaluated across a balanced mix of:
- instruction following and conversational usefulness;
- factual question answering, with explicit uncertainty handling;
- reasoning and multi-step problem solving;
- writing, summarization, and transformation;
- coding fundamentals;
- Indonesian and English, with other languages added only when supported by adequate data and evaluation.

A broad capability claim must be supported by a documented evaluation set. Fine-tuning can improve task behavior, but it does not guarantee that a small adapter will exceed the base model or remove the base model's limitations.

## Data and model governance

1. Record each dataset's source, license/terms, collection date, and processing steps.
2. Do not train on private, confidential, or personal data without an appropriate legal basis and safeguards.
3. Keep evaluation examples separate from training data; check for leakage.
4. Treat dataset metadata as provenance, not proof that a license permits model training.
5. Record the exact base-model identifier, revision, license, tokenizer, package versions, and adapter configuration for every experiment.
6. Do not commit model weights, adapters, raw corpora, credentials, or large artifacts to Git.
7. Publish model cards and limitations with every release.

## Independent research track

ETHE may later implement its own tokenizer, decoder-only Transformer, and pretraining loop for educational and architectural research. This track is separate from the Qwen-based general-purpose release path. Results must clearly distinguish a scratch-trained ETHE model from a Qwen-derived ETHE adapter.

## Resource strategy

- Use small, bounded experiments before full runs.
- Prefer adapter training over full fine-tuning for the initial phase.
- Set explicit limits for runtime, steps, sequence length, batch size, and checkpoint storage.
- Save resumable checkpoints and record the configuration used.
- Never start unattended or unbounded training jobs by default.
- CI tests must not download foundation-model weights; model-loading tests should use mocks or tiny local fixtures.
