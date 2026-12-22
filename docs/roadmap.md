# ETHE Roadmap

**Strategy:** Hybrid  
**Primary focus:** General-purpose language assistant  
**Initial foundation candidate:** `Qwen/Qwen3.5-2B-Base` (subject to model-card, license, compatibility, and hardware verification)

Milestones are complete only when implementation, automated tests, documentation, and CI validation pass. A planned milestone is not considered implemented merely because its directory exists.

## Foundation

- [x] 00 — Repository foundation, packaging, and quality gates
- [x] 01 — Validated configuration system
- [ ] 02 — Dataset ingestion, provenance, cleaning, deduplication, and deterministic splits (implementation added; CI lint failure found and fix committed; rerun pending)

## Primary hybrid model path

- [ ] 03 — Foundation-model decision and integration
  - Verify the exact Qwen model repository, revision, model card, license, tokenizer, chat template, Transformers compatibility, and supported hardware.
  - Add a model registry/configuration with explicit base-model identity.
  - Implement a lazy loader; do not download weights in CI.
- [ ] 04 — General-purpose instruction dataset (schema, validator, deterministic split CLI, manifest, and synthetic tests implemented; CI validation pending)
  - Apply the verified foundation model's chat template during the training-data formatting stage.
  - Add reviewed Indonesian/English, math, science, reasoning, writing, and coding corpora only after rights/privacy review.
  - Add near-duplicate and benchmark-contamination checks before real training.
- [ ] 05 — Parameter-efficient fine-tuning
  - Add SFT with LoRA first; add QLoRA after compatibility and memory tests.
  - Record adapter target modules, rank, alpha, dropout, sequence length, and quantization settings.
  - Support bounded runs, checkpoints, and resume.
- [ ] 06 — Training operations
  - Add reproducible training CLI, experiment manifests, logging, checkpoint rotation, and resource limits.
  - Keep model downloads and GPU training out of ordinary CI.
- [ ] 07 — General-purpose evaluation
  - Build a held-out benchmark for instruction following, QA, reasoning, writing, coding, and Indonesian/English.
  - Compare the adapted model against the unmodified base model.
  - Track regressions, uncertainty, and known limitations.
- [ ] 08 — Inference and packaging
  - Load the declared base model plus ETHE adapter.
  - Add generation settings, input validation, and a simple CLI/API.
  - Verify clean-environment reproducibility.
- [ ] 09 — Model card and release
  - Publish exact base-model attribution, adapter details, dataset provenance summary, evaluation results, limitations, and usage requirements.

## Independent from-scratch research track

- [ ] R1 — Tokenizer experiments
- [ ] R2 — Decoder-only Transformer implementation
- [ ] R3 — Small-scale language-model pretraining
- [ ] R4 — Compare scratch model behavior with the foundation-model adaptation path

This research track is intentionally separate. It must not delay the primary hybrid path, and scratch-trained checkpoints must not be described as Qwen-based adapters (or vice versa).

## Release gates

A model is not ready for release until:
1. dataset rights and provenance have been reviewed;
2. train/evaluation separation and leakage checks are documented;
3. training configuration and base-model revision are recorded;
4. evaluation includes a base-model comparison and regression review;
5. model-card attribution and limitations are complete;
6. no secrets, private data, or unapproved model artifacts are included.
