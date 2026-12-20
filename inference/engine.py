"""Inference engine for versioned ETHE checkpoints."""
from pathlib import Path

import torch

from model.aether import AetherModel
from model.config import AetherConfig
from tokenizer.tokenizer import CharacterTokenizer
from tokenizer.sentencepiece_tokenizer import SentencePieceTokenizer


DEFAULT_CHECKPOINT = "releases/v0.6/checkpoints/ethe_v0_6_best.pt"
DEFAULT_TOKENIZER = "releases/v0.6/tokenizer/tokenizer.model"


def _config_from_checkpoint(checkpoint):
    raw = checkpoint.get("config") or checkpoint.get("model_config")
    if not isinstance(raw, dict):
        raise ValueError(
            "Checkpoint tidak memiliki dictionary 'config' atau 'model_config'."
        )

    aliases = {
        "vocab_size": ("vocab_size", "vocab"),
        "embedding_dim": ("embedding_dim", "n_embd", "d_model"),
        "num_layers": ("num_layers", "n_layer", "layers"),
        "num_heads": ("num_heads", "n_head", "heads"),
        "context_length": ("context_length", "block_size", "max_seq_len"),
        "dropout": ("dropout",),
    }
    normalized = {}
    for target, candidates in aliases.items():
        for key in candidates:
            if key in raw:
                normalized[target] = raw[key]
                break
    required = ("vocab_size", "embedding_dim", "num_layers", "num_heads", "context_length")
    missing = [key for key in required if key not in normalized]
    if missing:
        raise ValueError(
            "Konfigurasi checkpoint tidak lengkap; field yang hilang: "
            + ", ".join(missing)
        )
    normalized.setdefault("dropout", 0.0)
    return AetherConfig.from_dict(normalized)


class ETHEChatEngine:
    def __init__(
        self,
        checkpoint_path=DEFAULT_CHECKPOINT,
        tokenizer_path=DEFAULT_TOKENIZER,
        device=None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = None
        self.tokenizer = None
        self.load_error = None
        self._load()

    @property
    def ready(self):
        return self.model is not None and self.tokenizer is not None

    def _load(self):
        if not self.checkpoint_path.is_file():
            self.load_error = f"Checkpoint tidak ditemukan: {self.checkpoint_path}"
            return
        if not self.tokenizer_path.is_file():
            self.load_error = f"Tokenizer tidak ditemukan: {self.tokenizer_path}"
            return

        try:
            checkpoint = torch.load(
                self.checkpoint_path,
                map_location=self.device,
                weights_only=False,
            )
            if not isinstance(checkpoint, dict):
                raise ValueError("Format checkpoint harus berupa dictionary.")

            config = _config_from_checkpoint(checkpoint)
            if self.tokenizer_path.suffix == ".model":
                tokenizer = SentencePieceTokenizer(self.tokenizer_path)
            else:
                tokenizer = CharacterTokenizer.load(str(self.tokenizer_path))

            if tokenizer.vocab_size != config.vocab_size:
                raise ValueError(
                    "Ukuran vocabulary tokenizer tidak cocok dengan checkpoint: "
                    f"{tokenizer.vocab_size} != {config.vocab_size}."
                )

            state_dict = checkpoint.get("model_state_dict")
            if not isinstance(state_dict, dict):
                raise ValueError("Checkpoint tidak memiliki 'model_state_dict'.")

            model = AetherModel(config).to(self.device)
            model.load_state_dict(state_dict, strict=True)
            model.eval()

            self.model = model
            self.tokenizer = tokenizer
        except Exception as exc:
            self.load_error = (
                f"Gagal memuat ETHE dari {self.checkpoint_path}: "
                f"{type(exc).__name__}: {exc}"
            )

    @torch.inference_mode()
    def reply(self, message, history=None, max_new_tokens=160, temperature=0.8):
        if not self.ready:
            raise RuntimeError(self.load_error or "Model belum siap.")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Pesan tidak boleh kosong.")

        transcript = ""
        for item in (history or [])[-4:]:
            if not isinstance(item, dict):
                continue
            role = "User" if item.get("role") == "user" else "Assistant"
            content = str(item.get("content", "")).strip()
            if content:
                transcript += f"{role}: {content}\n"
        prompt = transcript + f"User: {message.strip()}\nAssistant:"
        token_ids = self.tokenizer.encode(prompt)
        if not token_ids:
            raise ValueError("Prompt tidak menghasilkan token.")

        context_length = self.model.config.context_length
        token_ids = token_ids[-context_length:]
        input_ids = torch.tensor(
            [token_ids], dtype=torch.long, device=self.device
        )
        output = self.model.generate(
            input_ids,
            max_new_tokens=max(1, min(int(max_new_tokens), 300)),
            temperature=max(0.2, min(float(temperature), 1.5)),
        )
        generated = output[0, len(token_ids):].tolist()
        answer = self.tokenizer.decode(generated).split("\n")[0].strip()
        return answer or "(Model belum menghasilkan teks. Coba lagi.)"
