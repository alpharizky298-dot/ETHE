"""Run exactly one real LoRA optimizer step and save a disposable adapter checkpoint.

By default this uses a tiny synthetic conversation to validate the complete
model/LoRA/forward/backward/save path. Pass --dataset to test a JSONL dataset.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import yaml

from ethe.training.sft import (
    create_lora_config,
    encode_conversations,
    read_sft_jsonl,
)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("config must be a YAML mapping")
    return value


def _synthetic_records() -> list[dict[str, Any]]:
    return [
        {
            "messages": [
                {"role": "user", "content": "Apa itu model bahasa?"},
                {
                    "role": "assistant",
                    "content": (
                        "Model bahasa adalah sistem AI yang mempelajari pola bahasa "
                        "untuk memahami dan menghasilkan teks."
                    ),
                },
            ]
        }
    ]


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "smoke-test-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training/sft-lora.yaml"),
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/model/qwen3.5-2b-base.yaml"),
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional real JSONL dataset; omit to use one synthetic smoke-test record.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/ethe-lora-smoke-test"),
    )
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()

    if args.max_length < 8:
        parser.error("--max-length must be at least 8")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")

    train_cfg = _load_yaml(args.config)
    model_cfg = _load_yaml(args.model_config)
    model_section = train_cfg.get("model", {})
    lora_cfg = train_cfg.get("lora", {})
    model_id = model_cfg.get("model_id") or model_section.get("model_id")
    revision = model_cfg.get("revision") or model_section.get("revision")
    if not model_id or not revision:
        raise ValueError("a model_id and immutable revision are required")

    if args.dataset is None:
        records = _synthetic_records()
        dataset_kind = "synthetic-smoke-test"
    else:
        records = read_sft_jsonl(args.dataset)
        dataset_kind = "jsonl:" + str(args.dataset)

    try:
        import torch
        from peft import PeftConfig, get_peft_model
        from transformers import AutoModelForMultimodalLM, AutoProcessor, DataCollatorForSeq2Seq
    except ImportError as exc:
        raise SystemExit(
            "Training dependencies are missing. Install the training extra "
            "with a PyTorch build suitable for this runtime."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "This 2B LoRA smoke test requires a CUDA GPU runtime. "
            "Select a GPU runtime in Colab and rerun."
        )

    print(f"Dataset: {dataset_kind} ({len(records)} conversation(s))")
    print(f"Loading processor: {model_id}@{revision}")
    processor = AutoProcessor.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("processor does not expose a tokenizer")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer must define pad_token_id or eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token

    examples = encode_conversations(records, tokenizer, max_length=args.max_length)
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )
    batch = collator(examples)

    print(f"Loading base model: {model_id}")
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype="auto",
        device_map=args.device_map,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    model = get_peft_model(
        model,
        create_lora_config(
            rank=int(lora_cfg.get("rank", 16)),
            alpha=int(lora_cfg.get("alpha", 32)),
            dropout=float(lora_cfg.get("dropout", 0.05)),
        ),
    )
    model.train()

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("LoRA did not expose any trainable parameters")
    trainable_count = sum(parameter.numel() for parameter in trainable)
    total_count = sum(parameter.numel() for parameter in model.parameters())

    input_device = model.get_input_embeddings().weight.device
    batch = {key: value.to(input_device) for key, value in batch.items()}
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate)
    optimizer.zero_grad(set_to_none=True)

    print("Running one forward/backward/optimizer step...")
    output = model(**batch)
    loss = output.loss
    if loss is None or not torch.isfinite(loss).item():
        raise RuntimeError(f"training loss is missing or non-finite: {loss}")
    loss.backward()

    gradients = [
        parameter.grad
        for parameter in trainable
        if parameter.grad is not None
    ]
    if not gradients:
        raise RuntimeError("no LoRA gradients were produced")
    if not all(torch.isfinite(gradient).all().item() for gradient in gradients):
        raise RuntimeError("non-finite LoRA gradients detected")
    grad_norm = math.sqrt(
        sum(float(torch.sum(gradient.detach().float() ** 2).item()) for gradient in gradients)
    )
    if not math.isfinite(grad_norm) or grad_norm <= 0:
        raise RuntimeError(f"invalid LoRA gradient norm: {grad_norm}")

    optimizer.step()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    saved_config = PeftConfig.from_pretrained(args.output_dir)

    report = {
        "status": "PASS",
        "model_id": model_id,
        "revision": revision,
        "dataset": dataset_kind,
        "conversation_count": len(records),
        "encoded_example_count": len(examples),
        "sequence_length": len(examples[0]["input_ids"]),
        "loss": float(loss.detach().float().item()),
        "gradient_norm": grad_norm,
        "gradient_tensor_count": len(gradients),
        "trainable_parameters": trainable_count,
        "total_parameters": total_count,
        "optimizer_steps": 1,
        "adapter_config_class": type(saved_config).__name__,
        "checkpoint_dir": str(args.output_dir),
    }
    _write_report(args.output_dir, report)

    print("\nETHE LORA ONE-BATCH TEST: PASS")
    print(f"Loss: {report['loss']:.6f}")
    print(f"Gradient norm: {grad_norm:.6f}")
    print(f"Trainable parameters: {trainable_count:,}")
    print(f"Gradient tensors: {len(gradients)}")
    print(f"Optimizer steps: 1")
    print(f"Adapter checkpoint: {args.output_dir}")
    print(f"Report: {args.output_dir / 'smoke-test-report.json'}")


if __name__ == "__main__":
    main()
