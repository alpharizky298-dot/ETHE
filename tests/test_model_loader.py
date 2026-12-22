import pytest

from ethe.models import DEFAULT_FOUNDATION_MODEL_ID, FoundationModelSpec


def test_default_foundation_model_is_qwen35_base():
    spec = FoundationModelSpec()
    assert spec.model_id == DEFAULT_FOUNDATION_MODEL_ID
    assert spec.model_id == "Qwen/Qwen3.5-2B-Base"
    spec.validate()


def test_model_spec_rejects_empty_model_id():
    with pytest.raises(ValueError, match="model_id"):
        FoundationModelSpec(model_id=" ").validate()


def test_model_spec_rejects_empty_revision():
    with pytest.raises(ValueError, match="revision"):
        FoundationModelSpec(revision=" ").validate()
