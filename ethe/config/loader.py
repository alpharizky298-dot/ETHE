"""Load YAML configuration into validated dataclasses."""

from pathlib import Path
from typing import Any

import yaml

from ethe.config.schema import DataConfig, ETHEConfig, ModelConfig, TrainingConfig


def _section(raw: dict[str, Any], name: str, allowed: set[str]) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"configuration section '{name}' must be a mapping")
    unknown = set(value) - allowed
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"unknown key(s) in '{name}': {names}")
    return value


def load_config(path: str | Path) -> ETHEConfig:
    """Read a YAML file, reject unknown keys, and validate all settings."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a YAML mapping")

    allowed_sections = {"model", "data", "training"}
    unknown_sections = set(raw) - allowed_sections
    if unknown_sections:
        names = ", ".join(sorted(unknown_sections))
        raise ValueError(f"unknown configuration section(s): {names}")

    model = ModelConfig(**_section(
        raw, "model",
        {"vocab_size", "d_model", "n_heads", "n_layers", "max_seq_len", "dropout"},
    ))
    data = DataConfig(**_section(
        raw, "data",
        {"train_path", "validation_path", "test_path",
         "train_ratio", "validation_ratio", "test_ratio"},
    ))
    training = TrainingConfig(**_section(
        raw, "training",
        {"seed", "batch_size", "learning_rate", "weight_decay",
         "epochs", "max_steps", "gradient_clip", "output_dir"},
    ))

    result = ETHEConfig(model=model, data=data, training=training)
    result.validate()
    return result
