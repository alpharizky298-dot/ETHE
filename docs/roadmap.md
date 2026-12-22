# ETHE Roadmap

**Strategy:** Hybrid  
**Primary focus:** General-purpose language assistant  
**Initial foundation candidate:** `Qwen/Qwen3.5-2B-Base` (subject to model-card, license, compatibility, and hardware verification)

Milestones are complete only when implementation, tests, documentation, and CI validation pass.

## Foundation

- [x] 00 — Repository foundation, packaging, and quality gates
- [x] 01 — Validated configuration system
- [ ] 02 — Dataset ingestion, provenance, cleaning, deduplication, and deterministic splits (implementation exists; milestone review pending)

## Primary hybrid model path

- [ ] 03 — Foundation-model decision and integration
  - Verify model repository, immutable revision, model card, license, tokenizer/chat template, Transformers compatibility, and supported hardware.
  - Do not download weights in ordinary CI.
- [x] 04 — General-purpose instruction dataset (text schema, validator, deterministic split CLI, manifest, and synthetic tests; CI passed)
  - Add reviewed Indonesian/English, math, science, reasoning, writing, and coding corpora only after rights/privacy review.
  - Add near-duplicate and benchmark-contamination checks before real training.
- [ ] 05 — Parameter-efficient fine-tuning (text-only LoRA SFT engine with assistant-only loss masking implemented; CI validation pending)
  - Pin and verify the exact base-model revision before a real run.
  - Validate the Qwen chat-template mask against the pinned tokenizer revision.
  - Add QLoRA only after compatibility and memory tests.
- [ ] 06 — Training operations
  - Add reproducible experiment tracking, logging, checkpoint rotation, resource limits, and runtime validation.
  - Keep model downloads and GPU training out of ordinary CI.
- [ ] 07 — General-purpose evaluation
  - Build held-out benchmarks for instruction following, QA, reasoning, writing, coding, and Indonesian/English.
  - Compare the adapted model with the untouched base model and track regressions.
- [ ] 08 — Inference and packaging
  - Load the declared base model plus ETHE adapter.
  - Add generation settings, input validation, and a simple CLI/API.
- [ ] 09 — Model card and release
  - Publish base-model attribution, adapter details, dataset provenance, evaluation, limitations, and usage requirements.

## Independent from-scratch research track

- [ ] R1 — Tokenizer experiments
- [ ] R2 — Decoder-only Transformer implementation
- [ ] R3 — Small-scale language-model pretraining
- [ ] R4 — Compare scratch model behavior with the foundation-model adaptation path

Keep this research track separate from the Qwen-based adapter path.

## Release gates

A model is not ready for release until:
1. dataset rights and provenance have been reviewed;
2. train/evaluation separation and leakage checks are documented;
3. training configuration and immutable base-model revision are recorded;
4. evaluation includes a base-model comparison and regression review;
5. model-card attribution and limitations are complete;
6. no secrets, private data, or unapproved model artifacts are included.
