# ETHE Model Strategy

## Decision

- Development strategy: **Hybrid**
- Product focus: **General-purpose conversational language model**
- Initial foundation candidate: `Qwen/Qwen3.5-2B-Base`
- Initial adaptation method: supervised fine-tuning (SFT) with LoRA
- Follow-up option: QLoRA after quantization and hardware compatibility are validated

This is a project decision, not a claim that the model has already been integrated or trained.

## Why start from a foundation model?

Starting from an existing pretrained model avoids the cost of reproducing large-scale pretraining before ETHE has a mature dataset, compute budget, and evaluation suite. It lets the project focus first on data quality, instruction behavior, reproducibility, and evaluation.

The trade-off is that the initial ETHE model inherits the foundation model's architecture, tokenizer, pretrained knowledge, and limitations. The ETHE adapter is a derivative adaptation artifact; it is not a new foundation model trained from scratch.

## Candidate verification checklist

Before writing the integration code, verify and record:

- exact Hugging Face repository ID and immutable revision;
- model card and license terms for weights and associated assets;
- whether the selected checkpoint is a Base or instruction-tuned variant;
- tokenizer files, special tokens, and chat-template availability;
- Transformers and related library versions required by the architecture;
- supported dtype, attention implementation, quantization path, and hardware;
- any model-specific usage restrictions or attribution requirements.

Do not silently switch from a Base checkpoint to an instruction-tuned checkpoint. Record the reason and update configs and documentation if the candidate changes.

## Fine-tuning approach

1. Prepare and review source datasets.
2. Convert approved examples into a normalized messages schema.
3. Apply the model's official chat template; do not invent token IDs or replace its tokenizer.
4. Keep validation and test data isolated from training.
5. Run a small smoke test before any long training job.
6. Start with LoRA and bounded training steps.
7. Evaluate the adapter against the untouched base model on the same held-out suite.
8. Save adapter weights, tokenizer/model references, training config, metrics, and provenance manifest.

QLoRA is a later optimization, not an assumption that every model architecture and GPU combination will work automatically.

## General-purpose evaluation areas

- instruction adherence and response relevance;
- factual QA and calibrated uncertainty;
- reasoning and quantitative problem solving;
- summarization and writing transformations;
- coding and debugging fundamentals;
- Indonesian and English quality;
- safety, refusal behavior, and prompt robustness.

Report the benchmark construction, scoring method, and limitations. Avoid broad claims based on a few hand-picked examples.

## Ownership and attribution

| Component | Ownership |
|---|---|
| Foundation weights and architecture | Original model publisher |
| Foundation tokenizer and template | Original model publisher |
| ETHE source-data selection and curation | ETHE project, subject to source rights |
| ETHE preprocessing and instruction formatting | ETHE project |
| Fine-tuning recipe and adapter | ETHE project, subject to base-model terms |
| Evaluation suite and experiment reports | ETHE project |
| Inference integration and packaging | ETHE project |

## Resource and artifact policy

- Use small experiments before scaling.
- Set maximum steps, runtime, sequence length, batch size, and storage limits.
- Save checkpoints at defined intervals and test resume behavior.
- Keep model weights, adapters, raw datasets, and secrets out of Git.
- CI must not download large models or require a GPU.
- Use external artifact storage and commit metadata, checksums, and reproducible configs.

## Separate from-scratch research

ETHE retains a separate educational track for tokenizer experiments, Transformer implementation, and small-scale pretraining. Its code and outputs must be clearly separated from the Qwen adaptation pipeline so that project attribution remains accurate.
