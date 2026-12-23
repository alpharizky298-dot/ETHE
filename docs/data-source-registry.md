# ETHE dataset source registry

This is a cautious starting point for a mixed public + ETHE-original dataset. A
dataset-card license label is a discovery signal, not proof that every underlying
record is cleared for model training, redistribution, or commercial use. No source
below is automatically approved for production training.

## Public source candidates

| Source | Focus | Dataset-card license | Language | Status |
|---|---|---|---|---|
| [MetaMathQA-40K](https://huggingface.co/datasets/meta-math/MetaMathQA-40K) | Math reasoning | MIT | English | Review required |
| [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | Conversation / instruction following | Apache-2.0 | English | Review required |

### Source-specific notes

- **MetaMathQA-40K:** the dataset card declares MIT and describes math examples
  derived from GSM8K and MATH training data. Review upstream terms and provenance too.
- **Smol-SmolTalk:** the dataset card declares Apache-2.0 and tags the corpus as
  synthetic, but each row also has a `source` field and the preview includes several
  source families (including OpenHermes-derived rows). Preserve that row-level source
  field and review the underlying source terms separately; do not assume the card's
  blanket label resolves every upstream license. It is English-focused, not a source
  of Indonesian coverage.
- **OpenHermes-2.5 is excluded:** its owner says the compilation contains subsets
  with different licenses, so a blanket license is not appropriate.
- **Kai_V2 is deferred:** its card declares Apache-2.0 and Indonesian/English/Japanese
  coverage, but the hosted viewer currently reports a JSON parsing error. Inspect raw
  files and provenance manually before adding an importer.

## Bounded public import

Install the optional dependency:

```bash
python -m pip install -e ".[data]"
```

Find each dataset's immutable 40-character commit SHA in its Hugging Face repository
history, then import a small sample:

```bash
python scripts/download_public_datasets.py \
  --source metamath40k --revision 87ca97443e45b7487708b3aeb77402efad023f86 \
  --max-samples 1000 --seed 42 \
  --output data/interim/metamath40k-review.jsonl

python scripts/download_public_datasets.py \
  --source smol-smoltalk --revision f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc \
  --max-samples 1000 --seed 42 \
  --output data/interim/smol-smoltalk-review.jsonl
```

The importer streams data, pins an immutable revision, preserves the upstream
`source` field as part of each record's provenance where present, and writes a
sidecar manifest.
Each row is marked `REVIEW_REQUIRED:<dataset-card-license>`. The ETHE preparation
pipeline rejects these markers. A human reviewer must inspect source and upstream
terms, privacy, factual quality, and intended use before changing the marker to an
approved license value. Do not commit downloaded corpora or private review data.

## ETHE-original synthetic data

Create original examples specifically for ETHE. Do not treat unverified model outputs
as ground truth. Prioritize Indonesian and English instruction following, multi-turn
clarification, mathematics with independently checked solutions, programming with
executable checks, science with traceable references, and safe uncertainty handling.

Use the canonical JSONL schema from
[instruction-dataset.md](instruction-dataset.md). Use
`source: "ETHE-original-reviewed"` and `license: "MIT"` only when the contributor
has authority to contribute the original work under the repository's MIT license.
Record reviewer, review date, topic, and verification method in a separate review log.
Never include personal, private, confidential, or sensitive information.

Human-review every synthetic example. Recalculate math, test code safely, and verify
factual claims against reliable references. Keep generated-but-unreviewed records
separate from approved data.

## Initial pilot mix

After source review, begin with a small pilot:
- 40% ETHE-original reviewed examples, with strong Indonesian representation.
- 30% approved general instruction/conversation examples.
- 30% approved mathematics and reasoning examples.

This is an experiment starting point, not a universal optimum. Record per-source
counts and compare validation behavior by language and task. Keep the test split
untouched.
