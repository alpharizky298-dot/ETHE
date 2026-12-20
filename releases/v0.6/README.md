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

See [training_metrics.json](training_metrics.json) for epoch-by-epoch values. The metric is tied to the original validation corpus and does not prove general-purpose capability.

## Release contents

- `checkpoints/ethe_v0_6_best.pt`
- `tokenizer/tokenizer.model`
- `tokenizer/vocab.json`
- `training_metrics.json`

## Inference

Install dependencies with `python -m pip install -r requirements.txt`, then run from the repository root:

```bash
python -m inference.chat
```

The inference engine checks tokenizer vocabulary size and loads the state dictionary strictly. PyTorch checkpoint loading uses `weights_only=True`; the checkpoint must contain only tensors and supported primitive containers. The integration test in `test/test_v06_inference.py` verifies loading and short text generation against the published artifacts in CI.

## Re-training

Run `python -m training.train_v06` to train a new v0.6-compatible experiment using `data/dataset.txt` and this tokenizer. New artifacts are written under `checkpoints/` and `training/runs/`; the published checkpoint in this directory is never overwritten.

This does not exactly reproduce the original release run because the original corpus/provenance and all original training details are not archived here.

## Limitations

ETHE v0.6 is an experimental model, not a production-ready assistant. Its corpus is small and its outputs can be repetitive, incorrect, or incoherent. Do not use it for high-stakes decisions.

## License

See the repository root [LICENSE](../../LICENSE).
