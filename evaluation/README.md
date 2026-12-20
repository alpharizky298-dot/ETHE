# ETHE evaluation

Prepare the deterministic data splits first:

```bash
python -m training.data_pipeline
```

Evaluate the published checkpoint against the held-out test split:

```bash
python -m evaluation.evaluate \
  --checkpoint releases/v0.6/checkpoints/ethe_v0_6_best.pt \
  --data data/processed/test.jsonl
```

The evaluator reports token-weighted cross entropy and perplexity. Compare
models only when tokenizer, test corpus, tokenization, and scoring procedure
are identical. Never tune against the final test split.

Perplexity is corpus-dependent and is not a measure of factual accuracy,
reasoning, safety, or general intelligence. Record qualitative samples and
task-specific evaluations alongside these metrics.
