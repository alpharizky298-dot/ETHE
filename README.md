# ETHE

ETHE is an experimental, open-source character-level language model built for learning how decoder-only Transformers work. It includes a tokenizer, text dataset, causal self-attention model, training loop, checkpoint resume, command-line generation, and a local web chat interface.

> **Status:** educational prototype. The character-level model is not a general-purpose assistant. Its responses depend on the quality and size of the training corpus.

## Features

- Decoder-only Transformer with causal self-attention
- Character-level tokenizer with vocabulary persistence
- Next-character training objective
- Contiguous train/validation split to avoid overlapping-window leakage
- Validation loss and perplexity reporting
- Checkpoint save/resume
- Interactive command-line generation
- Local Flask chat interface (ETHE Chat)

## Project structure

```text
ETHE/
├── app.py
├── data/
│   └── dataset.txt
├── inference/
│   ├── chat.py
│   └── engine.py
├── model/
│   ├── aether.py
│   └── config.py
├── static/
│   ├── chat.js
│   └── style.css
├── templates/
│   └── chat.html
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
- Flask 3.0+

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Dataset

Put UTF-8 plain text in `data/dataset.txt`. Use a sufficiently large corpus with consistent character coverage. The validation segment must use characters that occur in the training segment. Keep datasets you have permission to use and document their sources.

## Train the model

Run commands from the repository root:

```bash
python -m training.train
```

Training writes `checkpoints/ethe_v0_3_latest.pt` and `checkpoints/vocab.json`. If the checkpoint exists, training resumes from its next epoch. To start fresh, move or delete that checkpoint and vocabulary file first.

## Launch ETHE Chat

After training has created the checkpoint and vocabulary:

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser. The server binds to localhost only. Stop it with Ctrl+C.

If the model has not been trained yet, the web page still opens but the chat endpoint reports that training is required.

## Command-line generation

```bash
python -m inference.chat
```

Type `exit` to stop.

## Tests

```bash
python test/test.py
```

## Limitations

ETHE currently uses character-level tokens, a small Transformer, and basic sampling. The current dataset is only a starting sample; meaningful dialogue requires a much larger, carefully prepared conversational corpus and substantial training. The web chat interface does not make the underlying model more capable. Do not use it for factual, medical, legal, or other high-stakes decisions.

## License

See [LICENSE](LICENSE).
