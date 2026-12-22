from pathlib import Path

import pytest

from ethe.config import load_config
from ethe.config.schema import DataConfig, ModelConfig


def test_load_complete_config():
    config = load_config("configs/ethe-small.yaml")
    assert config.model.d_model == 256
    assert config.model.n_heads == 4
    assert config.data.train_ratio == pytest.approx(0.8)
    assert config.training.seed == 42


def test_model_rejects_incompatible_attention_dimensions():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=250, n_heads=4).validate()


def test_data_ratios_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1.0"):
        DataConfig(train_ratio=0.7, validation_ratio=0.2, test_ratio=0.2).validate()


def test_loader_rejects_unknown_keys(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("model:\n  d_model: 128\n  hidden_magic: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown key"):
        load_config(path)


def test_loader_rejects_non_mapping_root(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("- not-a-config-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="root"):
        load_config(path)
