"""Stable exact-text deduplication."""

import hashlib
from collections.abc import Iterable

from ethe.data.records import TextRecord


def deduplicate_records(
    records: Iterable[TextRecord],
) -> tuple[list[TextRecord], int]:
    """Keep the first occurrence of each exact normalized text."""
    seen: set[str] = set()
    unique: list[TextRecord] = []
    duplicates = 0
    for record in records:
        digest = hashlib.sha256(record.text.encode("utf-8")).hexdigest()
        if digest in seen:
            duplicates += 1
            continue
        seen.add(digest)
        unique.append(record)
    return unique, duplicates
