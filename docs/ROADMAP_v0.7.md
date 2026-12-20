# ETHE v0.7 — Foundation roadmap

## Goal

Establish reproducible data preparation and held-out evaluation before
increasing parameter count or changing the published v0.6 architecture.

## Milestones

- [x] Deterministic record-level corpus preparation.
- [x] Duplicate removal before splitting.
- [x] Train/validation/test JSONL outputs.
- [x] Token-weighted cross-entropy and perplexity evaluator.
- [x] Unit tests for split determinism and leakage separation.
- [ ] Add dataset provenance manifest for every external corpus.
- [ ] Add benchmark tasks for instruction following and factuality.
- [ ] Add experiment registry with configuration and environment metadata.
- [ ] Establish a larger, license-cleared Indonesian/English corpus.
- [ ] Run baseline evaluation and publish the report.

## Acceptance criteria

1. Every data record has a stable content hash.
2. Exact normalized duplicates cannot cross splits.
3. Test split is not used for training or hyperparameter selection.
4. Evaluation reports the number of records and target tokens.
5. Results include checkpoint, tokenizer, dataset, and metric definitions.
6. Published v0.6 artifacts remain immutable.

## Non-goals for this milestone

- Claiming parity with commercial or frontier AI systems.
- Increasing model size without data and compute evidence.
- Treating a lower perplexity as proof of better reasoning or factuality.
