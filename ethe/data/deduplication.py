"""Stable exact-text deduplication with provenance conflict protection."""

import hashlib
from collections.abc import Iterable

from ethe.data.records import TextRecord


def deduplicate_records(
    records: Iterable[TextRecord],
) -> tuple[list[TextRecord], int]:
    """Keep exact duplicates only when their source and license metadata agree.

    Identical text with conflicting provenance is ambiguous and must be reviewed
    rather than silently inheriting whichever metadata happened to appear first.
    """
    seen: dict[str, TextRecord] = {}
    unique: list[TextRecord] = []
    duplicates = 0
    for record in records:
        digest = hashlib.sha256(record.text.encode("utf-8")).hexdigest()
        previous = seen.get(digest)
        if previous is not None:
            if (previous.source, previous.license) != (record.source, record.license):
                raise ValueError(
                    "duplicate text has conflicting provenance: "
                    f"source/license {previous.source!r}/{previous.license!r} "
                    f"versus {record.source!r}/{record.license!r}; "
                    "resolve source and license metadata before deduplication"
                )
            duplicates += 1
            continue
        seen[digest] = record
        unique.append(record)
    return unique, duplicates
