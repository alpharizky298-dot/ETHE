# ETHE

ETHE is an experimental, open-source character-level language model built for learning how decoder-only Transformers work. It includes a tokenizer, text dataset, causal self-attention model, training loop, checkpoint resume, and interactive inference.

> **Status:** educational prototype. The current character tokenizer and small model are not intended to provide general-purpose assistant capabilities.

## Features

- Decoder-only Transformer with causal self-attention
- Character-level tokenizer with vocabulary persistence
- Next-character training objective
- Contiguous train/validation split to avoid overlapping-window leakage
- Validation loss and perplexity reporting
- Checkpoint save/resume
- Interactive command-line generation

## Project structure

```text
ETHE/
├── data/
│   └── dataset.txt
├── inference/
│   └── chat.py
├── model/
│   ├── aether.py
│   └── config.py
├── tokenizer/
│   └── tokenizer.py
├── training/
│   ├── dataset.py
│   └── train.py
├── test/
│   └── test.py
├── checkpoints/          # generated locally; do not commit large checkpoints
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10+
- PyTorch 2.0+

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Dataset

Put UTF-8 plain text in `data/dataset.txt`. Use a sufficiently large corpus with consistent character coverage. The validation segment must use characters that occur in the training segment. Keep datasets you have permission to use and document their sources.

## Train

Run commands from the repository root:

```bash
python -m training.train
```

Training writes `checkpoints/ethe_v0_3_latest.pt` and `checkpoints/vocab.json`. If the checkpoint exists, training resumes from its next epoch. To start fresh, move or delete that checkpoint and vocabulary file first.

## Generate

```bash
python -m inference.chat
```

Type `exit` to stop.

## Tests

```bash
python test/test.py
```

## Limitations

ETHE currently uses character-level tokens, a small Transformer, and a basic sampling strategy. Generated text quality depends heavily on corpus size and quality. A lower training loss does not by itself prove useful language understanding.

## License

See [LICENSE](LICENSE).
