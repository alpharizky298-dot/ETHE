# ETHE v0.8 — Data & Training Intelligence

## Objective

Make model-development decisions reproducible and evidence-based before changing
model scale. v0.8 prioritizes provenance, experiment traceability, held-out
benchmarking, and safe checkpoint promotion.

## Milestones

- [x] Provenance-aware local dataset builder (merged in v0.7).
- [x] Deterministic train/validation/test preparation (v0.7).
- [x] Token-weighted next-token evaluation (v0.7).
- [x] Content-addressed experiment registry with artifact hashes.
- [ ] Add task-level benchmark definitions with documented answer keys and scoring.
- [ ] Add evaluation reports that bind results to checkpoint, tokenizer, and dataset hashes.
- [ ] Add checkpoint promotion gate with explicit baseline comparison.
- [ ] Build a license-reviewed, privacy-reviewed Indonesian/English corpus.
- [ ] Run reproducible baseline and publish evidence with limitations.

## Quality gates

1. The test split is never used for training or hyperparameter selection.
2. Every experiment records checkpoint, tokenizer, config, dataset, and metrics hashes.
3. Benchmark prompts and scoring rules are versioned.
4. Checkpoint promotion requires compatible evaluation protocols and no regression
   on protected benchmark groups.
5. No training run or performance improvement is claimed without actual run artifacts.
6. Existing v0.6 release artifacts remain unchanged.

## Non-goals

- Claiming parity with frontier or commercial AI systems.
- Scaling parameters before corpus quality and compute budget are understood.
- Treating perplexity as a complete measure of instruction following, factuality,
  reasoning, or safety.
