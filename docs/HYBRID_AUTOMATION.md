# ETHE Hybrid Autonomous Pipeline

## Operating model

GitHub is the source of truth for code, review, tests, experiment metadata, and
release history. Google Colab is an on-demand GPU worker. Colab sessions are
ephemeral and cannot be assumed to run continuously or start themselves from
GitHub Actions. A user must start/authorize a Colab runtime and grant Drive
access. Once started, notebook cells can execute the approved experiment,
checkpoint to Drive, and upload metrics/artifacts to a branch or release after
validation.

## Pipeline

1. **Change** — work on a feature branch; never train or commit directly to main.
2. **CI** — GitHub Actions compiles Python and runs unit/integration tests on PRs.
3. **Data gate** — prepare normalized, deduplicated train/validation/test JSONL
   files. Inspect provenance and split counts. Test data is held out.
4. **GPU session** — start the Colab notebook manually, select an available
   runtime, and mount the user's Google Drive. The notebook must display the
   planned configuration and limits before training.
5. **Checkpoint** — save resumable checkpoints to Drive at epoch boundaries;
   keep best and latest separately. Never overwrite releases/v0.6.
6. **Evaluation** — evaluate the best checkpoint only against validation while
   tuning; use test only for final, infrequent reporting.
7. **Promotion** — upload code, metrics, and model artifacts to a feature
   branch. Open a PR. CI and human review precede merging/release.

## Cost and resource guardrails

Default policy for the initial free-first phase:

- Paid cloud compute budget: **Rp0**. Do not enable paid Colab, paid GPU
  services, or paid GitHub runners without explicit owner approval.
- One Colab training session at a time.
- Maximum planned session duration: 90 minutes; stop earlier if the runtime
  warns of quota or disconnect risk.
- Maximum planned training work per session: 500 optimizer steps, further
  constrained by available runtime and memory.
- No automatic retries that can create paid usage.
- No public endpoint or always-on GPU process.
- If a runtime ends, resume only from the latest verified Drive checkpoint.
- Before any paid compute is considered, show provider, hourly price, maximum
  session estimate, storage cost, and total cap; require explicit approval.

These are project policy limits, not guarantees of Colab availability or
runtime duration. Free-tier quotas and GPU availability are controlled by
Google and can change.

## Checkpoint contract

Every checkpoint intended for resumption should include:

- model state dict;
- optimizer state dict;
- scheduler state dict, when used;
- epoch and global step;
- best validation metric;
- random-number generator states;
- exact model/training configuration;
- tokenizer identifier/hash;
- dataset manifest/hash;
- code commit SHA.

Write to a temporary file, flush/close it, then atomically rename. Keep at
least `latest` and `best`; periodically retain a small number of dated
recovery copies. Verify that a checkpoint can be loaded before deleting older
copies. Keep Drive as the working backup and GitHub Releases or LFS as the
versioned distribution location only for intentionally published artifacts.
Never commit secrets or private/raw datasets.

## Evaluation and promotion gates

- CI must pass.
- Dataset provenance and license must be documented.
- Train/validation/test splits must be disjoint.
- Compare runs using the same tokenizer and held-out evaluation corpus.
- Record token-weighted cross entropy, perplexity, evaluated tokens, config,
  commit, and checkpoint hash.
- A new checkpoint is a candidate, not automatically a release.
- Do not promote solely because training loss fell; inspect validation loss,
  qualitative samples, memorization, and task-specific benchmark results.
- The test split is not used for tuning or early stopping.

## Security

- Store GitHub credentials only in GitHub Actions secrets or the authorized
  Colab secret store; never paste tokens into notebooks, source files, logs,
  or chat.
- Grant the minimum repository permissions needed. CI should use read-only
  permissions unless a specific publishing job is explicitly authorized.
- Treat datasets, notebook outputs, model checkpoints, and downloaded archives
  as untrusted input. Validate file types, sizes, hashes, and provenance.
- Do not run arbitrary shell commands embedded in dataset text.
- Do not publish personal, confidential, or unlicensed data.
- Keep model artifacts separate from source code and review large binary files.
- Never allow an automated agent to merge directly to main or publish a release
  without passing required checks and the repository's review policy.

## Current implementation status

- Implemented in v0.7 foundation PR: deterministic data preparation, held-out
  split generation, checkpoint evaluation, a bounded resumable training runner,
  and unit tests for checkpoint persistence.
- Existing GitHub Actions runs tests; they do not provide a GPU.
- Colab training remains a user-started/authorized session. A truly unattended
  GPU worker requires a separately provisioned runner and explicit budget.
- The v0.7 runner resumes model weights, optimizer state, epoch/batch cursor,
  global step, validation-best metric, and Torch RNG state. It verifies model
  configuration, dataset/tokenizer hashes, batch size, seed, and learning rate
  before resuming. Validation loss uses non-overlapping windows so each target
  token is counted once. There is no LR scheduler in this runner, so no scheduler
  state is required. Resume behavior still requires CI and a real Colab smoke
  test before a model run is trusted.

## Running the v0.7 runner

Prepare the JSONL splits first, then run from the repository root:

```bash
python -m training.resumable_runner --steps-per-session 500 --max-minutes 90
```

To continue from the latest verified checkpoint:

```bash
python -m training.resumable_runner --resume training/runs/v0.7/latest.pt
```

The runner defaults to 500 steps and 90 minutes maximum per session, writes
`latest.pt`, `best.pt`, and `metrics.json`, and never writes into `releases/v0.6`.
Keep these artifacts on private Drive storage unless deliberately reviewed for
publication. A session is not considered a successful training experiment until
its checkpoint reload and evaluation have been verified.
