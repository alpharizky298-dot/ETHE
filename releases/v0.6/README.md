# ETHE v0.6

Experimental decoder-only language model developed as an open-source research project.

## Architecture

- Decoder-only Transformer
- SentencePiece BPE tokenizer
- Embedding dimension: 128
- Transformer layers: 4
- Attention heads: 4
- Context length: 128
- Dropout: 0.1

## Training

- Optimizer: AdamW
- Learning rate: 0.0003
- Training epochs: 10
- Loss function: Cross Entropy
- Best validation loss: 3.0053

## Release Contents

- `checkpoints/ethe_v0_6_best.pt`
- `tokenizer/tokenizer.model`
- `tokenizer/vocab.json`
- `training_metrics.json`

## Limitations

ETHE v0.6 is an experimental model, not a production-ready AI system.

Its capabilities are limited by the size and quality of its training dataset.
The validation result should not be interpreted as proof of generalization
to unseen real-world data.

## Reproducibility

The checkpoint and tokenizer are provided as release artifacts.
Training and inference source code should be reviewed alongside this release
before attempting to reproduce the model.

## License

ETHE is distributed under the MIT License. See the repository root LICENSE file.
