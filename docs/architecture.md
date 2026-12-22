# ETHE Architecture

ETHE is developed as a modular, decoder-only language-model research codebase.

## Design principles

- Keep model, data, training, evaluation, and inference concerns separate.
- Put experiment parameters in version-controlled configuration files.
- Make data provenance and licensing review explicit.
- Keep datasets, checkpoints, credentials, and generated artifacts out of Git.
- Prefer small, testable components over monolithic scripts.
- Make experiments reproducible through recorded configuration and random seeds.

## Planned execution flow

1. Review and document dataset sources and licenses.
2. Normalize, filter, deduplicate, and split data without train/test leakage.
3. Train and version a tokenizer.
4. Implement and test the decoder-only Transformer.
5. Pretrain with validation, checkpoint recovery, and resource limits.
6. Evaluate on held-out data and documented benchmarks.
7. Expose generation through a stable inference interface.

## Initial scope

Version 0.1 establishes packaging, linting, tests, and reproducibility utilities.
The tokenizer, model, and training engine will be introduced in separate milestones.
