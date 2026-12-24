"""High-confidence PII and secret detection for dataset ingestion.

Findings contain category names and record locations only. Matched values are
never returned, logged, or written to manifests.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass


_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "email",
        re.compile(r"(?<![\\w.+-])[A-Z0-9._%+-]+@[A-Z0-9.-]+\\.[A-Z]{2,}(?![\\w.-])", re.I),
    ),
    (
        "phone_number",
        re.compile(r"(?<!\\w)(?:\\+\\d{1,3}[ .-]?)?(?:\\(?\\d{2,4}\\)?[ .-])\\d{3,4}[ .-]\\d{3,4}(?!\\w)"),
    ),
    ("aws_access_key", re.compile(r"\\bAKIA[0-9A-Z]{16}\\b")),
    ("github_token", re.compile(r"\\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\\b")),
    ("huggingface_token", re.compile(r"\\bhf_[A-Za-z0-9]{20,}\\b")),
    ("openai_api_key", re.compile(r"\\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\\b")),
    ("google_api_key", re.compile(r"\\bAIza[0-9A-Za-z_-]{30,}\\b")),
    ("slack_token", re.compile(r"\\bxox[baprs]-[A-Za-z0-9-]{10,}\\b")),
    ("bearer_token", re.compile(r"(?i)\\bbearer\\s+[A-Za-z0-9._~+/=-]{20,}")),
    ("jwt", re.compile(r"\\beyJ[A-Za-z0-9_-]{8,}\\.eyJ[A-Za-z0-9_-]{8,}\\.[A-Za-z0-9_-]{8,}\\b")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)


@dataclass(frozen=True)
class SensitiveFinding:
    """A sanitized finding; it deliberately excludes matched source text."""

    location: str
    categories: tuple[str, ...]


@dataclass(frozen=True)
class SensitiveDataReport:
    """Aggregate findings safe to print or persist."""

    records_scanned: int
    affected_records: int
    counts_by_category: dict[str, int]
    findings: tuple[SensitiveFinding, ...]

    @property
    def has_findings(self) -> bool:
        return self.affected_records > 0

    def summary(self) -> str:
        """Return a message containing counts and locations, never matched values."""
        if not self.has_findings:
            return f"Sensitive-data scan passed for {self.records_scanned} records"
        counts = ", ".join(
            f"{category}={count}"
            for category, count in sorted(self.counts_by_category.items())
        )
        locations = ", ".join(finding.location for finding in self.findings[:20])
        suffix = "; additional locations omitted" if len(self.findings) > 20 else ""
        return (
            f"Sensitive-data scan blocked {self.affected_records} of "
            f"{self.records_scanned} records ({counts}); locations: "
            f"{locations}{suffix}. Review and sanitize the source data."
        )


def scan_text(text: str) -> tuple[str, ...]:
    """Return detected categories without returning any matched content."""
    if not isinstance(text, str):
        raise TypeError("sensitive-data scanner input must be text")
    return tuple(
        category for category, pattern in _PATTERNS if pattern.search(text) is not None
    )


def scan_text_items(items: Iterable[tuple[str, str]]) -> SensitiveDataReport:
    """Scan labeled text items and aggregate sanitized findings."""
    findings: list[SensitiveFinding] = []
    counts: Counter[str] = Counter()
    records_scanned = 0
    for location, text in items:
        records_scanned += 1
        categories = scan_text(text)
        if categories:
            findings.append(SensitiveFinding(location, categories))
            counts.update(categories)
    return SensitiveDataReport(
        records_scanned=records_scanned,
        affected_records=len(findings),
        counts_by_category=dict(counts),
        findings=tuple(findings),
    )


def require_clean_report(report: SensitiveDataReport) -> None:
    """Fail closed when PII or likely credentials are present."""
    if report.has_findings:
        raise ValueError(report.summary())
