"""Run a real Qwen3.5 load and text-generation smoke test.

This downloads model files on first use. Run on a machine with sufficient RAM/VRAM.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import yaml


def load_model_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"model config not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("model config must be a YAML mapping")
    revision = config.get("revision")
    if not config.get("model_id") or not isinstance(revision, str):
        raise ValueError("model_id and immutable revision are required")
    if re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
        raise ValueError("revision must be a 40-character hexadecimal commit SHA")
    if type(config.get("trust_remote_code", False)) is not bool:
        raise ValueError("trust_remote_code must be a YAML boolean")
    if config.get("trust_remote_code", False):
        raise ValueError("trust_remote_code is disabled by ETHE security policy")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/model/qwen3.5-2b-base.yaml"),
    )
    parser.add_argument(
        "--prompt",
        default="Explain what a language model is in one short paragraph.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    config = load_model_config(args.config)

    try:
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
    except ImportError as exc:
        raise SystemExit(
            "Missing model dependencies. Install the training extra with a "
            "PyTorch build suitable for this runtime."
        ) from exc

    model_id = config["model_id"]
    revision = config["revision"]
    trust_remote_code = config.get("trust_remote_code", False)
    load_kwargs = {
        "revision": revision,
        "trust_remote_code": trust_remote_code,
        "local_files_only": args.local_files_only,
    }

    print(f"Loading processor: {model_id}@{revision}")
    processor = AutoProcessor.from_pretrained(model_id, **load_kwargs)

    print(f"Loading model with device_map={args.device_map!r}")
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        device_map=args.device_map,
        torch_dtype="auto",
        **load_kwargs,
    )
    model.eval()

    # Qwen3.5 stores its chat template on the tokenizer, not the
    # Qwen3VLProcessor wrapper. Use the tokenizer explicitly for text-only
    # smoke tests; the processor remains responsible for multimodal inputs.
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError(
            "Loaded processor does not expose a tokenizer; "
            "cannot run the text-only chat-template smoke test."
        )
    if not getattr(tokenizer, "chat_template", None):
        raise RuntimeError(
            "The loaded tokenizer has no chat_template. "
            "Check the model revision and Transformers version."
        )

    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": args.prompt}],
        }
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    print("Running a short generation pass...")
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )

    prompt_length = inputs["input_ids"].shape[-1]
    generated_ids = output_ids[0, prompt_length:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    if not response:
        raise RuntimeError("Model loaded, but generation returned empty text.")

    print("\nQWEN3.5 SMOKE TEST: PASS")
    print(f"Model: {model_id}")
    print(f"Revision: {revision}")
    print(f"Model class: {type(model).__name__}")
    print(f"Device: {model.device}")
    print(f"Generated tokens: {generated_ids.numel()}")
    print(f"Response: {response}")


if __name__ == "__main__":
    main()
