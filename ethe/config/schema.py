"""Typed configuration schema and validation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 8000
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    max_seq_len: int = 256
    dropout: float = 0.1

    def validate(self) -> None:
        for name in ("vocab_size", "d_model", "n_heads", "n_layers", "max_seq_len"):
            if getattr(self, name) <= 0:
                raise ValueError(f"model.{name} must be greater than zero")
        if self.d_model % self.n_heads != 0:
            raise ValueError("model.d_model must be divisible by model.n_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("model.dropout must be in the range [0, 1)")


@dataclass(frozen=True)
class DataConfig:
    train_path: str = "data/processed/train.txt"
    validation_path: str = "data/processed/validation.txt"
    test_path: str = "data/processed/test.txt"
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1

    def validate(self) -> None:
        for name in ("train_path", "validation_path", "test_path"):
            if not getattr(self, name).strip():
                raise ValueError(f"data.{name} must not be empty")
        ratios = (self.train_ratio, self.validation_ratio, self.test_ratio)
        if any(ratio <= 0.0 or ratio >= 1.0 for ratio in ratios):
            raise ValueError("data split ratios must each be between 0 and 1")
        if abs(sum(ratios) - 1.0) > 1e-6:
            raise ValueError("data split ratios must sum to 1.0")


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    batch_size: int = 8
    learning_rate: float = 0.0003
    weight_decay: float = 0.1
    epochs: int = 3
    max_steps: int = 0
    gradient_clip: float = 1.0
    output_dir: str = "artifacts/experiments"

    def validate(self) -> None:
        if self.seed < 0:
            raise ValueError("training.seed must be non-negative")
        for name in ("batch_size", "epochs"):
            if getattr(self, name) <= 0:
                raise ValueError(f"training.{name} must be greater than zero")
        if self.max_steps < 0:
            raise ValueError("training.max_steps must be non-negative")
        if self.learning_rate <= 0.0:
            raise ValueError("training.learning_rate must be greater than zero")
        if self.weight_decay < 0.0:
            raise ValueError("training.weight_decay must be non-negative")
        if self.gradient_clip <= 0.0:
            raise ValueError("training.gradient_clip must be greater than zero")
        if not self.output_dir.strip():
            raise ValueError("training.output_dir must not be empty")


@dataclass(frozen=True)
class ETHEConfig:
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig

    def validate(self) -> None:
        self.model.validate()
        self.data.validate()
        self.training.validate()
