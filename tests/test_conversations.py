"""Tests for the general-purpose conversation dataset pipeline."""

import json

import pytest

from ethe.data.conversations import (
    Conversation,
    Message,
    prepare_conversation_dataset,
    read_conversations,
)


def _sample(index: int) -> dict:
    return {
        "id": f"sample-{index}",
        "source": "ETHE synthetic tests",
        "license": "CC0-1.0",
        "messages": [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": f"Question {index}?"},
            {"role": "assistant", "content": f"Answer {index}."},
        ],
    }


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_reads_valid_conversation_jsonl(tmp_path):
    source = tmp_path / "conversations.jsonl"
    _write_jsonl(source, [_sample(1)])
    records = read_conversations(source)
    assert records == [
        Conversation(
            messages=(
                Message(role="system", content="Be helpful."),
                Message(role="user", content="Question 1?"),
                Message(role="assistant", content="Answer 1."),
            ),
            source="ETHE synthetic tests",
            license="CC0-1.0",
            conversation_id="sample-1",
        )
    ]


@pytest.mark.parametrize(
    "messages, message",
    [
        ([{"role": "assistant", "content": "Hello"}], "at least two"),
        (
            [
                {"role": "user", "content": "Hi"},
                {"role": "user", "content": "Again"},
                {"role": "assistant", "content": "Hello"},
            ],
            "expected assistant",
        ),
        (
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "system", "content": "Late system"},
            ],
            "final message must be an assistant",
        ),
        (
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "Follow-up"},
            ],
            "final message must be an assistant",
        ),
        (
            [
                {"role": "user", "content": "Hi"},
                {"role": "tool", "content": "result"},
                {"role": "assistant", "content": "Hello"},
            ],
            "unsupported role",
        ),
        (
            [
                {"role": ["user"], "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ],
            "unsupported role",
        ),
        (
            [
                {"role": "user", "content": " "},
                {"role": "assistant", "content": "Hello"},
            ],
            "non-empty string",
        ),
    ],
)
def test_rejects_invalid_message_sequences(tmp_path, messages, message):
    source = tmp_path / "invalid.jsonl"
    _write_jsonl(
        source,
        [{"source": "test", "license": "CC0-1.0", "messages": messages}],
    )
    with pytest.raises(ValueError, match=message):
        read_conversations(source)


def test_rejects_missing_source_instead_of_using_input_filename(tmp_path):
    source = tmp_path / "looks-like-a-source.jsonl"
    row = _sample(1)
    row.pop("source")
    _write_jsonl(source, [row])

    with pytest.raises(ValueError, match="explicit source provenance is required"):
        read_conversations(source)


@pytest.mark.parametrize("source_value", ["unknown", "unspecified", "none", "  "])
def test_rejects_placeholder_source_provenance(tmp_path, source_value):
    source = tmp_path / "placeholder-source.jsonl"
    row = _sample(1)
    row["source"] = source_value
    _write_jsonl(source, [row])

    with pytest.raises(ValueError, match="source provenance"):
        read_conversations(source)


def test_rejects_missing_license_by_default(tmp_path):
    source = tmp_path / "missing-license.jsonl"
    row = _sample(1)
    row["license"] = "unspecified"
    _write_jsonl(source, [row, _sample(2), _sample(3)])
    with pytest.raises(ValueError, match="no explicit license metadata"):
        prepare_conversation_dataset(source, tmp_path / "out")


def test_rejects_unreviewed_license_even_when_missing_license_check_is_disabled(tmp_path):
    source = tmp_path / "unreviewed-license.jsonl"
    rows = [_sample(index) for index in range(3)]
    rows[0]["license"] = "REVIEW_REQUIRED:MIT"
    _write_jsonl(source, rows)
    with pytest.raises(ValueError, match="unreviewed license metadata"):
        prepare_conversation_dataset(source, tmp_path / "out", require_license=False)


@pytest.mark.parametrize(
    "field, conflicting_value",
    [
        ("source", "Different source"),
        ("license", "Apache-2.0"),
    ],
)
def test_rejects_duplicate_conversations_with_conflicting_provenance(
    tmp_path, field, conflicting_value
):
    source = tmp_path / "conflicting-provenance.jsonl"
    first = _sample(1)
    second = _sample(1)
    second["id"] = "same-content-different-record"
    second[field] = conflicting_value
    _write_jsonl(source, [first, second])

    with pytest.raises(ValueError, match="conflicting provenance"):
        prepare_conversation_dataset(source, tmp_path / "out")


def test_deduplicates_identical_conversations_with_matching_provenance(tmp_path):
    source = tmp_path / "matching-provenance.jsonl"
    first = _sample(1)
    second = _sample(1)
    second["id"] = "duplicate-id"
    _write_jsonl(source, [first, second, _sample(2), _sample(3)])

    manifest = prepare_conversation_dataset(source, tmp_path / "out")

    assert manifest["counts"]["raw"] == 4
    assert manifest["counts"]["duplicates_removed"] == 1
    assert manifest["counts"]["unique"] == 3


def test_prepares_reproducible_splits_and_manifest(tmp_path):
    source = tmp_path / "conversations.jsonl"
    rows = [_sample(index) for index in range(12)]
    rows.append(_sample(0))
    _write_jsonl(source, rows)

    first_output = tmp_path / "first"
    second_output = tmp_path / "second"
    first = prepare_conversation_dataset(source, first_output, seed=17)
    second = prepare_conversation_dataset(source, second_output, seed=17)

    assert first == second
    assert first["counts"] == {
        "raw": 13,
        "duplicates_removed": 1,
        "unique": 12,
        "train": 10,
        "validation": 1,
        "test": 1,
    }
    for name in ("train", "validation", "test"):
        assert (first_output / f"{name}.jsonl").read_bytes() == (
            second_output / f"{name}.jsonl"
        ).read_bytes()
    manifest = json.loads((first_output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["leakage_check"].startswith("exact conversation duplicates")
    assert manifest["license_counts"] == {"CC0-1.0": 12}
    assert manifest["unreviewed_license_metadata"] == 0


def test_rejects_duplicate_json_keys(tmp_path):
    source = tmp_path / "duplicate-keys.jsonl"
    source.write_text(
        '{"source":"source-a","source":"source-b","license":"CC0-1.0",'
        '"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_conversations(source)


def test_refuses_to_overwrite_existing_dataset_outputs(tmp_path):
    source = tmp_path / "input.jsonl"
    _write_jsonl(source, [_sample(1), _sample(2), _sample(3)])
    output = tmp_path / "out"
    output.mkdir()
    protected = output / "train.jsonl"
    protected.write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare_conversation_dataset(source, output)

    assert protected.read_text(encoding="utf-8") == "do not overwrite"


def test_refuses_output_path_that_would_overwrite_input(tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    source = output / "train.jsonl"
    _write_jsonl(source, [_sample(1), _sample(2), _sample(3)])

    with pytest.raises(ValueError, match="must not overwrite the input"):
        prepare_conversation_dataset(source, output)


def test_rejects_non_jsonl_input(tmp_path):
    source = tmp_path / "conversations.txt"
    source.write_text("not jsonl", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.jsonl"):
        read_conversations(source)


def test_rejects_invalid_jsonl(tmp_path):
    source = tmp_path / "broken.jsonl"
    source.write_text("{broken}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        read_conversations(source)


@pytest.mark.parametrize(
    "source_value",
    [
        "N/A", "n.a.", "NA", "nil", "null", "not applicable",
        "not available", "not provided", "not specified", "pending",
        "TBD", "TODO", "to be determined", "missing metadata",
        "no source", "unknown: source pending", "  UNKNOWN  ",
    ],
)
def test_rejects_common_source_placeholders(tmp_path, source_value):
    source = tmp_path / "placeholder-source.jsonl"
    row = _sample(1)
    row["source"] = source_value
    _write_jsonl(source, [row])
    with pytest.raises(ValueError, match="source provenance"):
        read_conversations(source)


@pytest.mark.parametrize(
    "license_value",
    [
        "N/A", "n.a.", "NA", "nil", "null", "not applicable",
        "not available", "not provided", "not specified", "pending",
        "TBD", "TODO", "to be determined", "to be reviewed",
        "missing", "missing metadata", "no license", "unknown license",
        "  UNSPECIFIED  ", "TBD - MIT", "not provided (MIT)",
        "unknown license: MIT", "no license (pending)",
    ],
)
def test_rejects_common_license_placeholders(tmp_path, license_value):
    source = tmp_path / "placeholder-license.jsonl"
    rows = [_sample(index) for index in range(1, 4)]
    rows[0]["license"] = license_value
    _write_jsonl(source, rows)
    with pytest.raises(ValueError, match="no explicit license metadata"):
        prepare_conversation_dataset(source, tmp_path / "out")


@pytest.mark.parametrize(
    "license_value",
    [
        "REVIEW_REQUIRED", "REVIEW_REQUIRED:MIT", "review required: MIT",
        "UNREVIEWED:CC-BY-4.0", "PENDING_REVIEW", "pending review: Apache-2.0",
        "NEEDS_REVIEW:MIT", "license_review_pending",
        "REVIEW-REQUIRED:MIT", "review-required - MIT",
        "pending-review: Apache-2.0", "needs-review (CC-BY-4.0)",
        "license-review-pending: MIT",
    ],
)
def test_rejects_incomplete_or_placeholder_license_labels(tmp_path, license_value):
    source = tmp_path / "review-license.jsonl"
    rows = [_sample(index) for index in range(1, 4)]
    rows[0]["license"] = license_value
    _write_jsonl(source, rows)
    with pytest.raises(
        ValueError,
        match="unreviewed license metadata|no explicit license metadata",
    ):
        prepare_conversation_dataset(source, tmp_path / "out", require_license=False)


@pytest.mark.parametrize("source_value", [None, 7, [], {}, True])
def test_rejects_non_string_source_metadata(tmp_path, source_value):
    source = tmp_path / "invalid-source-type.jsonl"
    row = _sample(1)
    row["source"] = source_value
    _write_jsonl(source, [row])
    with pytest.raises(ValueError, match="source provenance"):
        read_conversations(source)


@pytest.mark.parametrize("license_value", [None, 7, [], {}, True])
def test_rejects_non_string_license_metadata(tmp_path, license_value):
    source = tmp_path / "invalid-license-type.jsonl"
    row = _sample(1)
    row["license"] = license_value
    _write_jsonl(source, [row])
    with pytest.raises(ValueError, match="explicit license metadata"):
        read_conversations(source)


def test_allow_missing_license_is_only_a_preparation_override(tmp_path):
    source = tmp_path / "allow-missing-license.jsonl"
    rows = [_sample(index) for index in range(1, 4)]
    rows[0]["license"] = "not provided"
    _write_jsonl(source, rows)
    manifest = prepare_conversation_dataset(
        source, tmp_path / "out", require_license=False
    )
    assert manifest["missing_license_metadata"] == 1



def test_conversation_pipeline_checks_output_collision_before_parsing(tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    source = output / "train.jsonl"
    source.write_text("not valid JSONL", encoding="utf-8")

    with pytest.raises(ValueError, match="must not overwrite the input"):
        prepare_conversation_dataset(source, output)



def test_conversation_reader_rejects_oversized_message(tmp_path):
    from ethe.data.conversations import MAX_MESSAGE_CHARS

    source = tmp_path / "oversized.jsonl"
    row = _sample(1)
    row["messages"][1]["content"] = "x" * (MAX_MESSAGE_CHARS + 1)
    _write_jsonl(source, [row])
    with pytest.raises(ValueError, match="exceeds"):
        read_conversations(source)


def test_conversation_reader_rejects_oversized_record(tmp_path):
    from ethe.data.conversations import MAX_RECORD_BYTES

    source = tmp_path / "oversized-line.jsonl"
    source.write_text(" " * (MAX_RECORD_BYTES + 1) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="record exceeds"):
        read_conversations(source)


def test_conversation_reader_rejects_too_many_messages(tmp_path):
    from ethe.data.conversations import MAX_MESSAGES_PER_CONVERSATION

    source = tmp_path / "too-many-messages.jsonl"
    row = _sample(1)
    row["messages"] = (
        [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
        * (MAX_MESSAGES_PER_CONVERSATION // 2 + 1)
    )
    _write_jsonl(source, [row])
    with pytest.raises(ValueError, match="message count exceeds"):
        read_conversations(source)


def test_sft_pipeline_blocks_credentials_without_echoing_secret(tmp_path):
    source = tmp_path / "sensitive-conversations.jsonl"
    rows = [_sample(index) for index in range(1, 4)]
    secret = "ghp_abcdefghijklmnopqrstuvwxyz123456"
    rows[0]["messages"][1]["content"] = f"Use this token: {secret}"
    _write_jsonl(source, rows)
    output = tmp_path / "out"

    with pytest.raises(ValueError, match="Sensitive-data scan blocked") as error:
        prepare_conversation_dataset(source, output)

    assert secret not in str(error.value)
    assert not output.exists()
