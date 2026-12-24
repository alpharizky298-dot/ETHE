"""Run bounded, resumable text-only LoRA SFT for ETHE."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ethe.training.sft import (
    create_lora_config,
    encode_conversations,
    read_sft_jsonl,
    validate_sft_splits,
)


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"training config not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("training config must be a YAML mapping")
    required = {"model", "data", "lora", "training"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"training config missing sections: {', '.join(sorted(missing))}")
    return config


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_config(config: dict[str, Any], *, require_revision: bool = True) -> None:
    model = config["model"]
    data = config["data"]
    lora = config["lora"]
    training = config["training"]
    if not model.get("model_id"):
        raise ValueError("model.model_id is required")
    revision = model.get("revision")
    if require_revision and (
        not isinstance(revision, str) or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None
    ):
        raise ValueError(
            "model.revision must be a 40-character immutable commit SHA before training"
        )
    if revision and (
        not isinstance(revision, str) or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None
    ):
        raise ValueError("model.revision must be a 40-character hexadecimal commit SHA")
    if type(model.get("trust_remote_code", False)) is not bool:
        raise ValueError("model.trust_remote_code must be a YAML boolean")
    if model.get("trust_remote_code", False):
        raise ValueError("trust_remote_code is disabled by ETHE security policy")
    for key in ("train_file", "validation_file"):
        if not data.get(key):
            raise ValueError(f"data.{key} is required")
    if int(training.get("max_length", 0)) < 8:
        raise ValueError("training.max_length must be at least 8")
    if int(training.get("max_steps", 0)) < 0:
        raise ValueError("training.max_steps cannot be negative")
    if int(training.get("max_steps", 0)) == 0 and float(training.get("epochs", 0)) <= 0:
        raise ValueError("set positive training.epochs or training.max_steps")
    if int(lora.get("rank", 0)) < 1 or int(lora.get("alpha", 0)) < 1:
        raise ValueError("LoRA rank and alpha must be positive")
    if not 0 <= float(lora.get("dropout", -1)) < 1:
        raise ValueError("LoRA dropout must be in [0, 1)")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/training/sft-lora.yaml"))
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate config and datasets without loading weights",
    )
    args = parser.parse_args()

    config = _load_config(args.config)
    _validate_config(config, require_revision=not args.dry_run)
    train_path = Path(config["data"]["train_file"])
    validation_path = Path(config["data"]["validation_file"])
    if train_path.resolve() == validation_path.resolve():
        raise ValueError("train_file and validation_file must be different files")
    train_records = read_sft_jsonl(train_path)
    validation_records = read_sft_jsonl(validation_path)
    test_path_value = config["data"].get("test_file")
    test_records = None
    if test_path_value:
        test_path = Path(test_path_value)
        if test_path.resolve() in {train_path.resolve(), validation_path.resolve()}:
            raise ValueError("test_file must be different from train_file and validation_file")
        test_records = read_sft_jsonl(test_path)
    validate_sft_splits(train_records, validation_records, test_records)

    print(
        f"Validated {len(train_records)} training and "
        f"{len(validation_records)} validation conversations"
        + (f" and {len(test_records)} test conversations." if test_records is not None else ".")
    )
    if args.dry_run:
        if not config["model"].get("revision"):
            print(
                "WARNING: model.revision is not pinned; a real training run "
                "is blocked until it is set."
            )
        print("Dry run complete. No model weights were downloaded and no training was started.")
        return

    try:
        import torch
        from peft import get_peft_model
        from transformers import (
            AutoModelForMultimodalLM,
            AutoProcessor,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "Training dependencies are missing. Install with the PyTorch build for your runtime, "
            "then install requirements-training.txt."
        ) from exc

    model_cfg = config["model"]
    processor = AutoProcessor.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer must define pad_token_id or eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForMultimodalLM.from_pretrained(
        model_cfg["model_id"],
        revision=model_cfg["revision"],
        torch_dtype="auto",
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    max_length = int(config["training"]["max_length"])
    train_examples = encode_conversations(train_records, tokenizer, max_length=max_length)
    validation_examples = encode_conversations(
        validation_records, tokenizer, max_length=max_length
    )

    class EncodedDataset(torch.utils.data.Dataset):
        def __init__(self, examples: list[dict[str, list[int]]]):
            self.examples = examples

        def __len__(self) -> int:
            return len(self.examples)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            return self.examples[index]

    from transformers import DataCollatorForSeq2Seq

    lora_cfg = config["lora"]
    model = get_peft_model(
        model,
        create_lora_config(
            rank=int(lora_cfg["rank"]),
            alpha=int(lora_cfg["alpha"]),
            dropout=float(lora_cfg["dropout"]),
        ),
    )
    if bool(config["training"].get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    training_cfg = config["training"]
    output_dir = Path(training_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "model": model_cfg,
        "lora": lora_cfg,
        "training": training_cfg,
        "data": {
            "train_file": str(train_path),
            "train_sha256": _sha256(train_path),
            "validation_file": str(validation_path),
            "validation_sha256": _sha256(validation_path),
            "train_examples": len(train_examples),
            "validation_examples": len(validation_examples),
        },
        "note": (
            "Text-only SFT; assistant-message tokens are supervised, "
            "user/system tokens are masked."
        ),
    }
    _write_json(output_dir / "experiment-manifest.json", manifest)

    use_cuda = torch.cuda.is_available()
    bf16 = bool(training_cfg.get("bf16", True)) and use_cuda and torch.cuda.is_bf16_supported()
    fp16 = bool(training_cfg.get("fp16", False)) and use_cuda and not bf16
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(training_cfg.get("epochs", 1)),
        max_steps=int(training_cfg.get("max_steps", -1)),
        per_device_train_batch_size=int(training_cfg.get("batch_size", 1)),
        per_device_eval_batch_size=int(training_cfg.get("eval_batch_size", 1)),
        gradient_accumulation_steps=int(training_cfg.get("gradient_accumulation_steps", 8)),
        learning_rate=float(training_cfg.get("learning_rate", 2e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 0.0)),
        warmup_ratio=float(training_cfg.get("warmup_ratio", 0.03)),
        logging_steps=int(training_cfg.get("logging_steps", 10)),
        eval_strategy="steps",
        eval_steps=int(training_cfg.get("eval_steps", 100)),
        save_strategy="steps",
        save_steps=int(training_cfg.get("save_steps", 100)),
        save_total_limit=int(training_cfg.get("save_total_limit", 2)),
        gradient_checkpointing=bool(training_cfg.get("gradient_checkpointing", True)),
        bf16=bf16,
        fp16=fp16,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=int(training_cfg.get("seed", 42)),
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=EncodedDataset(train_examples),
        eval_dataset=EncodedDataset(validation_examples),
        data_collator=collator,
        processing_class=tokenizer,
    )
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(output_dir / "final-adapter"))
    metrics = dict(result.metrics)
    metrics.update(trainer.evaluate())
    _write_json(output_dir / "metrics.json", metrics)
    print(f"Training finished. Adapter and metrics saved under: {output_dir}")


if __name__ == "__main__":
    main()
