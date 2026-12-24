"""Foundation-model integration for ETHE."""

from ethe.models.huggingface import (
    DEFAULT_FOUNDATION_MODEL_ID,
    DEFAULT_FOUNDATION_MODEL_REVISION,
    FoundationModelSpec,
    load_foundation_model,
)

__all__ = [
    "DEFAULT_FOUNDATION_MODEL_ID",
    "DEFAULT_FOUNDATION_MODEL_REVISION",
    "FoundationModelSpec",
    "load_foundation_model",
]
