"""Tests for PII and credential detection without exposing matched values."""

import pytest

from ethe.data.sensitive_data import require_clean_report, scan_text, scan_text_items


@pytest.mark.parametrize(
    "text, category",
    [
        ("Contact person@example.org for details", "email"),
        ("Call +1 415-555-0132", "phone_number"),
        ("AWS key AKIA1234567890ABCDEF", "aws_access_key"),
        ("GitHub token ghp_abcdefghijklmnopqrstuvwxyz123456", "github_token"),
        ("Hugging Face token hf_abcdefghijklmnopqrstuvwxyz123456", "huggingface_token"),
        ("OpenAI key sk-proj-abcdefghijklmnopqrstuvwxyz123456", "openai_api_key"),
        ("Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345", "bearer_token"),
        ("-----BEGIN PRIVATE KEY-----", "private_key"),
    ],
)
def test_detects_sensitive_categories_without_returning_values(text, category):
    categories = scan_text(text)

    assert category in categories
    assert all(category_name in {
        "email", "phone_number", "aws_access_key", "github_token",
        "huggingface_token", "openai_api_key", "google_api_key",
        "slack_token", "bearer_token", "jwt", "private_key",
    } for category_name in categories)
    assert text not in categories


def test_clean_math_text_is_not_flagged():
    assert scan_text("Solve 2x + 3 = 7; the answer is x = 2.") == ()


def test_report_contains_only_sanitized_locations_and_counts():
    secret = "ghp_abcdefghijklmnopqrstuvwxyz123456"
    report = scan_text_items([("record[000001]", f"token={secret}")])

    assert report.has_findings
    assert report.counts_by_category == {"github_token": 1}
    assert secret not in report.summary()
    assert "record[000001]" in report.summary()


def test_fail_closed_rejects_findings_without_echoing_matched_value():
    secret = "sk-proj_abcdefghijklmnopqrstuvwxyz123456"
    report = scan_text_items([("record[000001]", secret)])

    with pytest.raises(ValueError, match="Sensitive-data scan blocked") as error:
        require_clean_report(report)

    assert secret not in str(error.value)
