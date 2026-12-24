"""Optional Hugging Face loader for the ETHE foundation model."""

from dataclasses import dataclass
import re

DEFAULT_FOUNDATION_MODEL_ID = "Qwen/Qwen3.5-2B-Base"
DEFAULT_FOUNDATION_MODEL_REVISION = "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"


@dataclass(frozen=True)
class FoundationModelSpec:
    """Identity and loading policy for a foundation model."""

    model_id: str = DEFAULT_FOUNDATION_MODEL_ID
    revision: str = DEFAULT_FOUNDATION_MODEL_REVISION
    trust_remote_code: bool = False

    def validate(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id must not be empty")
        if not isinstance(self.revision, str) or not re.fullmatch(
            r"[0-9a-fA-F]{40}", self.revision
        ):
            raise ValueError("revision must be an immutable 40-character commit SHA")


def load_foundation_model(
    spec: FoundationModelSpec | None = None,
    *,
    torch_dtype: str = "auto",
    device_map: str | None = "auto",
    local_files_only: bool = False,
):
    """Load Qwen3.5 and its processor using the model card's Auto class.

    Heavy dependencies are imported only when this function is called. The model
    files are downloaded by Hugging Face on first use unless cached locally.
    """
    selected = spec or FoundationModelSpec()
    selected.validate()

    try:
        from transformers import AutoModelForMultimodalLM, AutoProcessor
    except ImportError as exc:
        raise ImportError(
            "Model loading requires the optional training dependencies. "
            "Install them with: pip install -e '.[training]'"
        ) from exc

    load_kwargs = {
        "trust_remote_code": selected.trust_remote_code,
        "local_files_only": local_files_only,
    }
    if selected.revision is not None:
        load_kwargs["revision"] = selected.revision

    processor = AutoProcessor.from_pretrained(selected.model_id, **load_kwargs)
    model = AutoModelForMultimodalLM.from_pretrained(
        selected.model_id,
        torch_dtype=torch_dtype,
        device_map=device_map,
        **load_kwargs,
    )
    return model, processor
