# ETHE

ETHE is an experimental, open-source decoder-only language-model project. The repository contains the original character-level research prototype and the v0.6 SentencePiece release artifacts.

> **Status:** research/learning project. ETHE v0.6 is not a production-ready general-purpose assistant and has not been shown to match modern large language models.

## Current release

- **Latest published checkpoint:** [ETHE v0.6](releases/v0.6/README.md)
- **Checkpoint:** \`releases/v0.6/checkpoints/ethe_v0_6_best.pt\`
- **SentencePiece model:** \`releases/v0.6/tokenizer/tokenizer.model\`
- **Tokenizer vocabulary export:** \`releases/v0.6/tokenizer/vocab.json\`
- **Training metrics:** \`releases/v0.6/training_metrics.json\`

The v0.6 release uses a SentencePiece BPE tokenizer and a decoder-only Transformer (embedding 128, 4 layers, 4 heads, context length 128). Its best recorded validation loss is 3.0053. This metric is meaningful only relative to the exact validation corpus and is not evidence of broad language ability.

## Install

Python 3.10+ is recommended.

\`\`\`bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
# .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
\`\`\`

Install a PyTorch build appropriate for your hardware from the official PyTorch installation selector if the default package is unsuitable.

## Run v0.6 inference

From the repository root:

\`\`\`bash
python -m inference.chat
\`\`\`

The inference engine loads the v0.6 checkpoint and matching SentencePiece model by default. To use different artifacts, instantiate \`ETHEChatEngine(checkpoint_path=..., tokenizer_path=...)\`.

For the local web interface:

\`\`\`bash
python app.py
\`\`\`

Then open \`http://127.0.0.1:5000\`. The server binds to localhost. Do not expose the development server directly to the public internet.

## Legacy character-level prototype

The original training entry point, \`python -m training.train\`, still trains the character-level prototype and writes a v0.3-named checkpoint under \`checkpoints/\`. It is retained for historical reproducibility and is **not** the training pipeline used to produce the v0.6 release.

The v0.5 trainer is also retained as an earlier experiment. Do not mix its checkpoint or vocabulary with v0.6 artifacts.

## Tests

\`\`\`bash
python -m unittest discover -s test -p "test*.py" -v
python -m compileall -q model tokenizer training inference test
\`\`\`

## Project structure

\`\`\`text
ETHE/
├── app.py
├── data/
├── inference/
├── model/
├── releases/v0.6/
├── tokenizer/
├── training/
├── test/
└── .github/workflows/ci.yml
\`\`\`

## Limitations and responsible use

- The training corpus is small; the model may produce repetitive, incorrect, or incoherent text.
- The validation result should not be interpreted as proof of generalization to unseen real-world data.
- The repository does not yet contain a fully reproducible v0.6 training pipeline.
- Do not rely on ETHE for medical, legal, financial, safety-critical, or other high-stakes decisions.
- Use only datasets and dependencies whose licenses permit the intended use, and document their provenance.

## License

See [LICENSE](LICENSE).
