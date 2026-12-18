"""Configuration for the ETHE decoder-only Transformer."""
class AetherConfig:
    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        num_layers=2,
        num_heads=4,
        context_length=128,
        dropout=0.1,
    ):
        if vocab_size <= 0:
            raise ValueError("vocab_size harus lebih besar dari 0.")
        if embedding_dim <= 0 or num_layers <= 0 or num_heads <= 0:
            raise ValueError("embedding_dim, num_layers, dan num_heads harus positif.")
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim harus habis dibagi num_heads.")
        if context_length <= 0:
            raise ValueError("context_length harus lebih besar dari 0.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout harus berada pada rentang [0, 1).")

        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.context_length = int(context_length)
        self.dropout = float(dropout)

    def to_dict(self):
        return {
            "vocab_size": self.vocab_size,
            "embedding_dim": self.embedding_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "context_length": self.context_length,
            "dropout": self.dropout,
        }

    @classmethod
    def from_dict(cls, values):
        return cls(**values)
