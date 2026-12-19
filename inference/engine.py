"""Reusable inference engine for the experimental ETHE character model."""
from pathlib import Path

import torch

from model.aether import AetherModel
from model.config import AetherConfig
from tokenizer.tokenizer import CharacterTokenizer


class ETHEChatEngine:
    def __init__(self, checkpoint_path="checkpoints/ethe_v0_3_latest.pt",
                 tokenizer_path="checkpoints/vocab.json", device=None):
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
        if not self.checkpoint_path.is_file() or not self.tokenizer_path.is_file():
            self.load_error = (
                "Model belum dilatih. Jalankan 'python -m training.train' "
                "dari folder utama ETHE terlebih dahulu."
            )
            return
        try:
            checkpoint = torch.load(
                self.checkpoint_path, map_location=self.device, weights_only=False
            )
            config = AetherConfig.from_dict(checkpoint["config"])
            tokenizer = CharacterTokenizer.load(str(self.tokenizer_path))
            if tokenizer.vocab_size != config.vocab_size:
                raise ValueError("Vocabulary tidak cocok dengan checkpoint.")
            model = AetherModel(config).to(self.device)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            self.model = model
            self.tokenizer = tokenizer
        except Exception as exc:
            self.load_error = f"Gagal memuat model: {exc}"

    @torch.inference_mode()
    def reply(self, message, history=None, max_new_tokens=240, temperature=0.8):
        if not self.ready:
            raise RuntimeError(self.load_error or "Model belum siap.")
        message = message.strip()
        if not message:
            raise ValueError("Pesan tidak boleh kosong.")

        # Character-level model: preserve a short dialogue transcript as context.
        transcript = ""
        for item in (history or [])[-4:]:
            role = "Pengguna" if item.get("role") == "user" else "ETHE"
            content = str(item.get("content", "")).strip()
            if content:
                transcript += f"{role}: {content}\n"
        prompt = (transcript + f"Pengguna: {message}\nETHE:")[-self.model.config.context_length:]

        try:
            token_ids = self.tokenizer.encode(prompt)
        except ValueError as exc:
            raise ValueError(
                "Pesan berisi karakter yang belum ada di vocabulary training ETHE. "
                "Tambahkan karakter tersebut ke dataset lalu latih ulang."
            ) from exc

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        output = self.model.generate(
            input_ids,
            max_new_tokens=max(1, min(int(max_new_tokens), 300)),
            temperature=max(0.2, min(float(temperature), 1.5)),
        )
        generated = output[0, len(token_ids):].tolist()
        answer = self.tokenizer.decode(generated).split("\n")[0].strip()
        return answer or "(Model belum menghasilkan teks. Coba lagi.)"
