"""Typed text records with basic provenance metadata."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TextRecord:
    """A text sample and the metadata needed to trace its origin."""

    text: str
    source: str = "unknown"
    license: str = "unspecified"
    record_id: str | None = None

    def to_dict(self) -> dict[str, str]:
        """Serialize the record while omitting an absent identifier."""
        result = asdict(self)
        if self.record_id is None:
            result.pop("record_id")
        return result
