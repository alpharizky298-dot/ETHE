"""Interactive ETHE inference. Run: python -m inference.chat"""
from pathlib import Path

import torch

from model.aether import AetherModel
from model.config import AetherConfig
from tokenizer.tokenizer import CharacterTokenizer

CHECKPOINT_PATH = Path("checkpoints/ethe_v0_3_latest.pt")
TOKENIZER_PATH = Path("checkpoints/vocab.json")

def main():
    if not CHECKPOINT_PATH.is_file() or not TOKENIZER_PATH.is_file():
        raise FileNotFoundError(
            "Checkpoint/tokenizer belum ada. Jalankan "
            "'python -m training.train' dari root repository terlebih dahulu."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    config = AetherConfig.from_dict(checkpoint["config"])
    tokenizer = CharacterTokenizer.load(str(TOKENIZER_PATH))
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Vocabulary tidak cocok dengan checkpoint. Latih ulang model.")

    model = AetherModel(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("\n========== ETHE v0.3 ==========")
    print(f"Device: {device}")
    print("Ketik 'exit' untuk keluar.\n")

    while True:
        prompt = input("You: ").strip()
        if prompt.lower() == "exit":
            print("ETHE: Sampai jumpa.")
            break
        if not prompt:
            continue
        try:
            token_ids = tokenizer.encode(prompt)
        except ValueError as error:
            print(f"ETHE: {error}")
            continue

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        output_ids = model.generate(input_ids, max_new_tokens=100, temperature=0.8)
        new_tokens = output_ids[0, len(token_ids):].tolist()
        print("ETHE:", tokenizer.decode(new_tokens))
        print()


if __name__ == "__main__":
    main()
