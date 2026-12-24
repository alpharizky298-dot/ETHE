import sys
from types import ModuleType

import pytest

from ethe.models import (
    DEFAULT_FOUNDATION_MODEL_ID,
    DEFAULT_FOUNDATION_MODEL_REVISION,
    FoundationModelSpec,
    load_foundation_model,
)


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


def test_loader_uses_qwen_multimodal_auto_class(monkeypatch):
    calls = {}

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["processor"] = (model_id, kwargs)
            return "processor-instance"

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            calls["model"] = (model_id, kwargs)
            return "model-instance"

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoProcessor = FakeProcessor
    fake_transformers.AutoModelForMultimodalLM = FakeModel
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    spec = FoundationModelSpec(
        model_id="Qwen/Qwen3.5-2B-Base",
        revision="b1485b2fa6dfa1287294f269f5fb618e03d52d7c",
    )
    model, processor = load_foundation_model(spec, device_map="cpu")

    assert model == "model-instance"
    assert processor == "processor-instance"
    assert calls["processor"] == (
        spec.model_id,
        {
            "trust_remote_code": False,
            "local_files_only": False,
            "revision": spec.revision,
        },
    )
    assert calls["model"] == (
        spec.model_id,
        {
            "torch_dtype": "auto",
            "device_map": "cpu",
            "trust_remote_code": False,
            "local_files_only": False,
            "revision": spec.revision,
        },
    )


def test_loader_reports_missing_optional_dependencies(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match="optional training dependencies"):
        load_foundation_model()



def test_default_foundation_model_revision_is_pinned():
    spec = FoundationModelSpec()
    assert spec.revision == DEFAULT_FOUNDATION_MODEL_REVISION
    assert len(spec.revision) == 40


@pytest.mark.parametrize("revision", ["main", "latest", "v1", "not-a-commit"])
def test_model_spec_rejects_mutable_or_invalid_revisions(revision):
    with pytest.raises(ValueError, match="immutable 40-character commit SHA"):
        FoundationModelSpec(revision=revision).validate()
