# ETHE Experiment Registry

The registry stores an auditable record for each completed experiment. It hashes
the checkpoint, tokenizer, dataset manifest, config, and metrics files and stores
the hashes alongside the supplied JSON metadata.

## Register an experiment

Prepare:
- a checkpoint file;
- the dataset manifest created by `training/dataset_builder.py`;
- the exact tokenizer used for the run;
- a JSON object containing the model/training configuration;
- a JSON object containing evaluation metrics.

Then run from the repository root:

```bash
python -m training.experiment_registry \
  --name "ethe-v0.8-baseline-01" \
  --checkpoint training/runs/v0.8/best.pt \
  --dataset-manifest data/built/dataset_manifest.json \
  --tokenizer releases/v0.6/tokenizer/tokenizer.model \
  --config experiments/configs/baseline.json \
  --metrics evaluation/results/baseline.json \
  --notes "First controlled baseline"
```

The default output is `experiments/registry.jsonl`. Each line is one immutable
experiment entry. Re-registering identical inputs is idempotent.

## Integrity and interpretation

- Artifact hashes make accidental file changes detectable.
- The experiment ID is content-addressed from the name, artifact hashes, config,
  and metrics.
- A corrupt registry is rejected rather than silently overwritten.
- This tool records supplied metadata; it does not verify dataset licenses,
  independently validate metrics, run training, or select a production model.
- Compare runs only when tokenizer, held-out split, evaluation code, and metric
  definitions are compatible. Keep test data out of training and tuning.
- Never commit private, personal, or restricted dataset contents to the repository.
  Commit only manifests/reports that are safe to publish.
