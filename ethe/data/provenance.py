"""Shared fail-closed validation for dataset provenance metadata."""

from __future__ import annotations

import re
from typing import Any

_PLACEHOLDERS = {
    "", "na", "n a", "n/a", "n.a.", "nil", "null", "none",
    "not applicable", "not available", "not provided", "not specified",
    "pending", "tbd", "todo", "to be determined", "to be reviewed",
    "missing", "missing metadata", "no license", "no source",
    "unknown", "unspecified", "unknown license", "unknown source",
    "source pending", "dataset source pending", "unverified", "to be confirmed",
}


def normalize_metadata(value: str) -> str:
    """Normalize whitespace and case without changing meaningful punctuation."""
    return re.sub(r"\s+", " ", value.strip()).casefold()


def is_placeholder_metadata(value: Any) -> bool:
    """Return true for absent, non-string, or conventional placeholder metadata."""
    if not isinstance(value, str):
        return True
    normalized = normalize_metadata(value)
    if normalized in _PLACEHOLDERS:
        return True
    return normalized.startswith(
        tuple(f"{placeholder} " for placeholder in _PLACEHOLDERS if placeholder)
        + tuple(f"{placeholder}:" for placeholder in _PLACEHOLDERS if placeholder)
        + tuple(f"{placeholder}(" for placeholder in _PLACEHOLDERS if placeholder)
    )


def is_explicit_source(value: Any) -> bool:
    """A source must be a non-placeholder string naming an actual origin."""
    if is_placeholder_metadata(value):
        return False
    normalized = normalize_metadata(value)
    return not normalized.startswith(
        (
            "tbd ", "tbd:", "tbd-", "todo ", "todo:", "pending ",
            "pending:", "unknown ", "unknown:", "unknown-",
            "unverified ", "unverified:",
        )
    )


def is_explicit_license(value: Any) -> bool:
    """A license field must contain a non-placeholder string."""
    return not is_placeholder_metadata(value)


def license_requires_review(value: Any) -> bool:
    """Detect workflow markers that explicitly mean license review is incomplete."""
    if not isinstance(value, str):
        return False
    normalized = re.sub(r"[_-]+", " ", normalize_metadata(value))
    markers = (
        "review required", "unreviewed", "pending review",
        "needs review", "license review pending",
    )
    # Review markers are invalid wherever they appear; do not allow a valid-looking
    # license name to hide an unfinished-review marker in a suffix or annotation.
    return any(
        re.search(rf"(?<![a-z0-9]){re.escape(marker)}(?![a-z0-9])", normalized)
        is not None
        for marker in markers
    )
