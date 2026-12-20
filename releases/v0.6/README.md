# ETHE v0.6

Experimental decoder-only language model release.

## Architecture

- Decoder-only Transformer
- SentencePiece BPE tokenizer
- Embedding dimension: 128
- Transformer layers: 4
- Attention heads: 4
- Context length: 128
- Dropout: 0.1

## Training metrics

- Optimizer: AdamW
- Learning rate: 0.0003
- Training epochs: 10
- Loss function: Cross Entropy
- Best recorded validation loss: 3.0052743753

See [training_metrics.json](training_metrics.json) for the epoch-by-epoch values. Validation loss is not a standalone measure of general-purpose capability; the dataset is small and the validation set may not represent real-world use.

## Release contents

- \`checkpoints/ethe_v0_6_best.pt\`
- \`tokenizer/tokenizer.model\`
- \`tokenizer/vocab.json\`
- \`training_metrics.json\`

## Inference

From the repository root, install dependencies with \`python -m pip install -r requirements.txt\`, then run:

\`\`\`bash
python -m inference.chat
\`\`\`

The repository inference engine uses the SentencePiece model file and the v0.6 checkpoint. Loading also checks that tokenizer vocabulary size matches the checkpoint configuration and that the model state dictionary matches the repository architecture. If loading fails, the error is reported rather than silently falling back to a different model.

## Reproducibility and limitations

The checkpoint and tokenizer are provided as release artifacts. A complete, independently reproducible v0.6 training pipeline and full dataset provenance are not yet included. ETHE v0.6 is an experimental model, not a production-ready AI system. Its capabilities are limited by the size and quality of its training data and compute.

## License

See the repository root [LICENSE](../../LICENSE).
