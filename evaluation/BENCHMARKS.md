# ETHE Qualitative Benchmark

The starter set is `evaluation/benchmarks/core_v1.jsonl`. Each task has a stable
ID, category, prompt, and rubric. Treat this as a small smoke-test set, not a
representative or statistically robust benchmark.

## Run

```bash
python -m evaluation.run_benchmark \
  --checkpoint releases/v0.6/checkpoints/ethe_v0_6_best.pt \
  --tokenizer releases/v0.6/tokenizer/tokenizer.model \
  --tasks evaluation/benchmarks/core_v1.jsonl \
  --output evaluation/results/ethe_v0_6_core_v1.json
```

The runner records the checkpoint/tokenizer SHA-256, task set, generation
settings, outputs, and a blank human score field. It refuses to overwrite an
existing report unless `--overwrite` is supplied.

## Human scoring

Review every response against its task rubric. Score each task:
- **0 — Does not meet:** misses or contradicts the important criteria.
- **1 — Partially meets:** some criteria are met, but important omissions/errors remain.
- **2 — Meets:** all important criteria are met.

Write the score (0, 1, or 2) into `human_score` and concise evidence into
`reviewer_notes`. Keep the original unedited output report as an archival
copy before scoring. Ideally, use two independent reviewers and reconcile
disagreements.

## Interpretation and limitations

- Five starter tasks are only a smoke test; they cannot support broad claims
  about language ability, reasoning, factuality, safety, or general intelligence.
- The rubric is human-reviewed, not automatically graded.
- Compare checkpoints with the same task version, tokenizer, generation
  settings, and review procedure.
- Do not tune against a final held-out benchmark. Maintain separate development
  and final test task sets.
- Generated responses may contain errors. Human review is required before
  reporting scores or publishing examples.
