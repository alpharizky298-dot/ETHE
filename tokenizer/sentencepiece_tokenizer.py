"""SentencePiece adapter used by ETHE v0.6 inference."""
from pathlib import Path


class SentencePieceTokenizer:
    """Small, explicit wrapper around a SentencePiece model file."""

    def __init__(self, model_path, processor=None):
        self.model_path = Path(model_path)
        if processor is None:
            try:
                import sentencepiece as spm
            except ImportError as exc:
                raise RuntimeError(
                    "Dependency sentencepiece belum terpasang. "
                    "Jalankan: pip install -r requirements.txt"
                ) from exc
            processor = spm.SentencePieceProcessor(model_file=str(self.model_path))
        self.processor = processor

        if hasattr(self.processor, "get_piece_size"):
            self.vocab_size = int(self.processor.get_piece_size())
        else:
            self.vocab_size = int(self.processor.vocab_size())

        if self.vocab_size <= 0:
            raise ValueError("SentencePiece vocabulary kosong.")

    def encode(self, text):
        if not isinstance(text, str):
            raise TypeError("Input tokenizer harus berupa string.")
        return list(self.processor.encode(text, out_type=int))

    def decode(self, token_ids):
        return self.processor.decode([int(token_id) for token_id in token_ids])
