# ETHE instruction conversation dataset

Stage 04 defines a canonical text-only conversation format for supervised fine-tuning
(SFT). It deliberately separates data preparation from Qwen's chat-template rendering.
The model's processor/chat template will be applied in the training stage after its
exact revision and behavior are verified.

## JSONL schema

One conversation per line:

```json
{
  "id": "example-0001",
  "source": "dataset-or-origin-name",
  "license": "CC-BY-4.0",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Explain photosynthesis simply."},
    {"role": "assistant", "content": "Photosynthesis is the process..."}
  ]
}
```

Required fields:
- `messages`: at least one user message and one assistant response.
- Each message has a supported `role` and non-empty string `content`.
- Roles are `system`, `user`, and `assistant`. Tool messages are not accepted yet.
- A system message is optional and may appear only at the beginning.
- User and assistant messages alternate; the final message must be from the assistant.
- `source` and `license` are provenance fields. An explicit license is required by
  default when preparing a training dataset.
- `id` is optional and must be unique at source-authoring time.

The schema supports multi-turn exchanges. It currently does not support image, audio,
video, tool calls, or structured multimodal payloads.

## Prepare a dataset

Install the development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run:

```bash
python scripts/prepare_conversations.py \
  --input data/raw/instructions.jsonl \
  --output-dir data/processed/instructions \
  --seed 42
```

The output contains:
- `train.jsonl`
- `validation.jsonl`
- `test.jsonl`
- `manifest.json`

The default split is 80/10/10. At least three unique conversations are needed to
create three non-empty splits. The seeded shuffle makes the split reproducible for
the same input order and seed.

## Quality and leakage controls

The pipeline:
1. validates the message structure and role sequence;
2. rejects malformed JSONL and empty message content;
3. removes exact duplicate conversations using SHA-256 over canonical role/content
   messages (provenance metadata is intentionally excluded from the fingerprint);
4. splits only after exact deduplication;
5. checks that exact conversation fingerprints do not overlap between splits;
6. writes counts, source/license summaries, seed, ratios, and limitations to a manifest.

This does not detect semantic duplicates, paraphrases, benchmark contamination, or
related examples that leak answers across splits. Those need a separate near-duplicate
and benchmark-contamination review before training.

## Dataset acceptance policy

Before any record enters a real training corpus:
- verify the original source and its terms; a license string is not legal verification;
- use only data with permission compatible with the intended training and distribution;
- remove personal, private, confidential, and sensitive information;
- exclude content whose provenance is unknown or cannot be reviewed;
- check factual accuracy and response quality, especially in math, science, and code;
- avoid synthetic data loops where ETHE-generated answers are treated as ground truth;
- keep source attribution and a review log.

The pipeline rejects license values prefixed with `REVIEW_REQUIRED:` or
`UNREVIEWED:`, even when the missing-license check is disabled. This prevents a
dataset-card license label from silently becoming training approval.

See [the ETHE dataset source registry](data-source-registry.md) for public source
candidates, import instructions, and the ETHE-original synthetic data workflow.
