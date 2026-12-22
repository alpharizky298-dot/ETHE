"""Conservative and deterministic text normalization."""

import unicodedata

from ethe.data.records import TextRecord


def clean_record(record: TextRecord) -> TextRecord | None:
    """Normalize Unicode and whitespace; return None for empty samples."""
    normalized = unicodedata.normalize("NFC", record.text)
    normalized = " ".join(normalized.split())
    if not normalized:
        return None
    return TextRecord(
        text=normalized,
        source=record.source,
        license=record.license,
        record_id=record.record_id,
    )
