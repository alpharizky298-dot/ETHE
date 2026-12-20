"""Interactive ETHE chat. Run: python -m inference.chat"""
from inference.engine import ETHEChatEngine


def main():
    engine = ETHEChatEngine()
    if not engine.ready:
        raise RuntimeError(engine.load_error)

    print("\n========== ETHE v0.6 ==========")
    print(f"Device: {engine.device}")
    print("Ketik 'exit' untuk keluar.\n")

    history = []
    while True:
        prompt = input("You: ").strip()
        if prompt.lower() == "exit":
            print("ETHE: Sampai jumpa.")
            break
        if not prompt:
            continue
        try:
            answer = engine.reply(prompt, history=history)
            print("ETHE:", answer, "\n")
            history.extend([
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ])
        except (RuntimeError, ValueError) as exc:
            print(f"ETHE: {exc}\n")


if __name__ == "__main__":
    main()
