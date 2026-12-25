"""Tests for the lightweight SFT data preparation helpers."""

import json
from collections import UserDict


def _sft_helpers():
    from ethe.training.sft import encode_conversations, read_sft_jsonl

    return encode_conversations, read_sft_jsonl


def _pytest():
    import pytest

    return pytest


TRAINING_TEMPLATE = (
    '{%- for message in messages %}'
    '{%- if message.role == "user" %}{{ message.content }}'
    '{%- elif message.role == "assistant" %}{{ message.content }}'
    '{%- elif message.role == "tool" %}tool'
    '{%- endif %}'
    '{%- endfor %}'
)


class FakeTokenizer:
    chat_template = TRAINING_TEMPLATE

    def __init__(self, assistant_start=4):
        self.assistant_start = assistant_start

    def apply_chat_template(
        self,
        conversation,
        *,
        tokenize,
        add_generation_prompt,
        return_dict,
        return_assistant_tokens_mask,
        chat_template,
    ):
        assert tokenize is True
        assert add_generation_prompt is False
        assert return_dict is True
        assert return_assistant_tokens_mask is True
        assert "{% generation %}" in chat_template
        assert "{% endgeneration %}" in chat_template
        return {
            "input_ids": list(range(1, 13)),
            "assistant_masks": [
                1 if index >= self.assistant_start else 0 for index in range(12)
            ],
        }


def _record():
    return {
        "messages": [
            {"role": "user", "content": "Halo"},
            {"role": "assistant", "content": "Hai"},
        ],
        "source": "synthetic-test",
        "license": "CC0-1.0",
    }


def test_reads_valid_jsonl(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps(_record()) + "\n", encoding="utf-8")
    assert len(_sft_helpers()[1](source)) == 1


def test_rejects_empty_dataset(tmp_path):
    source = tmp_path / "empty.jsonl"
    source.write_text("", encoding="utf-8")
    with _pytest().raises(ValueError, match="empty"):
        _sft_helpers()[1](source)


def test_rejects_invalid_message_shape(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text(
        json.dumps({"messages": [{"role": "user"}]}) + "\n",
        encoding="utf-8",
    )
    with _pytest().raises(ValueError, match="invalid messages"):
        _sft_helpers()[1](source)


def test_rejects_non_object_final_message(tmp_path):
    source = tmp_path / "bad-final.jsonl"
    row = {"messages": [{"role": "user", "content": "Hi"}, None]}
    source.write_text(
        json.dumps(row) + "\n",
        encoding="utf-8",
    )
    with _pytest().raises(ValueError, match="final message"):
        _sft_helpers()[1](source)


def test_masks_user_tokens_and_trains_assistant_tokens():
    encode_conversations, _ = _sft_helpers()
    result = encode_conversations([_record()], FakeTokenizer(), max_length=32)
    assert result == [
        {
            "input_ids": list(range(1, 13)),
            "labels": [-100, -100, -100, -100, 5, 6, 7, 8, 9, 10, 11, 12],
        }
    ]


def test_rejects_silent_truncation_of_conversation():
    with _pytest().raises(ValueError, match="refusing silent truncation"):
        _sft_helpers()[0]([_record()], FakeTokenizer(), max_length=8)


def test_rejects_when_truncation_removes_all_assistant_tokens():
    with _pytest().raises(ValueError, match="refusing silent truncation"):
        _sft_helpers()[0]([_record()], FakeTokenizer(assistant_start=8), max_length=8)


def test_rejects_template_without_expected_qwen_branches():
    tokenizer = FakeTokenizer()
    tokenizer.chat_template = "not a supported template"
    with _pytest().raises(ValueError, match="unsupported chat template"):
        _sft_helpers()[0]([_record()], tokenizer, max_length=32)


def test_requires_reasonable_max_length():
    with _pytest().raises(ValueError, match="at least 8"):
        _sft_helpers()[0]([_record()], FakeTokenizer(), max_length=4)


def test_accepts_mapping_result_from_transformers_batch_feature():
    class MappingTokenizer(FakeTokenizer):
        def apply_chat_template(self, *args, **kwargs):
            return UserDict(super().apply_chat_template(*args, **kwargs))

    result = _sft_helpers()[0]([_record()], MappingTokenizer(), max_length=32)
    assert result[0]["labels"][4:] == list(range(5, 13))


def test_sft_reader_rejects_duplicate_json_keys(tmp_path):
    source = tmp_path / "duplicate-key.jsonl"
    source.write_text(
        '{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}],'
        '"source":"first","source":"second","license":"CC0-1.0"}\n',
        encoding="utf-8",
    )
    with _pytest().raises(ValueError, match="duplicate JSON key"):
        _sft_helpers()[1](source)


def test_sft_reader_rejects_invalid_role_sequence(tmp_path):
    source = tmp_path / "bad-sequence.jsonl"
    row = _record()
    row["messages"] = [
        {"role": "user", "content": "Hi"},
        {"role": "user", "content": "Again"},
        {"role": "assistant", "content": "Answer"},
    ]
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with _pytest().raises(ValueError, match="expected assistant"):
        _sft_helpers()[1](source)


def test_sft_reader_rejects_system_message_after_conversation_starts(tmp_path):
    source = tmp_path / "late-system.jsonl"
    row = _record()
    row["messages"] = [
        {"role": "user", "content": "Hi"},
        {"role": "system", "content": "Late instruction"},
        {"role": "assistant", "content": "Answer"},
    ]
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with _pytest().raises(ValueError, match="system message is only allowed"):
        _sft_helpers()[1](source)


def test_sft_reader_requires_source_provenance(tmp_path):
    source = tmp_path / "missing-source.jsonl"
    row = _record()
    row.pop("source")
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with _pytest().raises(ValueError, match="source provenance is required"):
        _sft_helpers()[1](source)


def test_sft_reader_requires_explicit_license_metadata(tmp_path):
    source = tmp_path / "missing-license.jsonl"
    row = _record()
    row.pop("license")
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with _pytest().raises(ValueError, match="explicit license metadata is required"):
        _sft_helpers()[1](source)


def test_sft_reader_rejects_unusable_license_labels(tmp_path):
    for license_name in ("unspecified", "unknown", "none"):
        source = tmp_path / f"{license_name}.jsonl"
        row = _record()
        row["license"] = license_name
        source.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with _pytest().raises(ValueError, match="explicit license metadata"):
            _sft_helpers()[1](source)


def test_sft_reader_rejects_unreviewed_license_labels(tmp_path):
    for license_name in ("REVIEW_REQUIRED:MIT", "UNREVIEWED:CC-BY-4.0"):
        source = tmp_path / "unreviewed.jsonl"
        row = _record()
        row["license"] = license_name
        source.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with _pytest().raises(ValueError, match="license review is required"):
            _sft_helpers()[1](source)


def test_sft_reader_rejects_common_source_placeholders(tmp_path):
    for source_value in (
        "N/A", "n.a.", "NA", "nil", "null", "not applicable",
        "not available", "not provided", "not specified", "pending",
        "TBD", "TODO", "to be determined", "missing metadata",
        "no source", "unknown: source pending",
    ):
        source = tmp_path / "placeholder-source.jsonl"
        row = _record()
        row["source"] = source_value
        source.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with _pytest().raises(ValueError, match="source provenance"):
            _sft_helpers()[1](source)


def test_sft_reader_rejects_common_license_placeholders(tmp_path):
    for license_value in (
        "N/A", "n.a.", "NA", "nil", "null", "not applicable",
        "not available", "not provided", "not specified", "pending",
        "TBD", "TODO", "to be determined", "to be reviewed",
        "missing", "missing metadata", "no license", "unknown license",
        "TBD - MIT", "not provided (MIT)", "unknown license: MIT",
    ):
        source = tmp_path / "placeholder-license.jsonl"
        row = _record()
        row["license"] = license_value
        source.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with _pytest().raises(ValueError, match="explicit license metadata"):
            _sft_helpers()[1](source)


def test_sft_reader_rejects_all_incomplete_license_review_markers(tmp_path):
    for license_value in (
        "REVIEW_REQUIRED", "REVIEW_REQUIRED:MIT", "review required: MIT",
        "UNREVIEWED:CC-BY-4.0", "PENDING_REVIEW",
        "pending review: Apache-2.0", "NEEDS_REVIEW:MIT",
        "license_review_pending", "REVIEW-REQUIRED:MIT",
        "review-required - MIT", "pending-review: Apache-2.0",
        "needs-review (CC-BY-4.0)", "license-review-pending: MIT",
    ):
        source = tmp_path / "review-license.jsonl"
        row = _record()
        row["license"] = license_value
        source.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with _pytest().raises(ValueError, match="license review is required"):
            _sft_helpers()[1](source)


def test_sft_reader_rejects_non_string_source_and_license(tmp_path):
    for field in ("source", "license"):
        for invalid_value in (None, 7, [], {}, True):
            source = tmp_path / "invalid-metadata-type.jsonl"
            row = _record()
            row[field] = invalid_value
            source.write_text(json.dumps(row) + "\n", encoding="utf-8")
            message = "source provenance" if field == "source" else "explicit license metadata"
            with _pytest().raises(ValueError, match=message):
                _sft_helpers()[1](source)



def test_sft_split_validation_rejects_exact_conversation_leakage():
    from ethe.training.sft import validate_sft_splits

    record = _record()
    duplicate = {
        "messages": [dict(message) for message in record["messages"]],
        "source": "another-source",
        "license": "Apache-2.0",
    }
    with _pytest().raises(ValueError, match="dataset leakage detected"):
        validate_sft_splits([record], [duplicate])


def test_sft_split_validation_accepts_disjoint_conversations():
    from ethe.training.sft import validate_sft_splits

    train = _record()
    validation = {
        **_record(),
        "messages": [
            {"role": "user", "content": "Pertanyaan berbeda"},
            {"role": "assistant", "content": "Jawaban berbeda"},
        ],
    }
    validate_sft_splits([train], [validation])



def test_sft_split_validation_checks_test_split_too():
    from ethe.training.sft import validate_sft_splits

    train = _record()
    validation = {
        **_record(),
        "messages": [
            {"role": "user", "content": "Validation Q"},
            {"role": "assistant", "content": "Validation A"},
        ],
    }
    with _pytest().raises(ValueError, match="both train and test"):
        validate_sft_splits([train], [validation], [train])


def test_sft_reader_rejects_oversized_message(tmp_path):
    from ethe.data.conversations import MAX_MESSAGE_CHARS

    source = tmp_path / "oversized-message.jsonl"
    row = _record()
    row["messages"][0]["content"] = "x" * (MAX_MESSAGE_CHARS + 1)
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with _pytest().raises(ValueError, match="exceeds"):
        _sft_helpers()[1](source)

def test_sft_reader_blocks_credentials_before_training(tmp_path):
    source = tmp_path / "credential.jsonl"
    row = _record()
    secret = "ghp_abcdefghijklmnopqrstuvwxyz123456"
    row["messages"][1]["content"] = f"Use this token: {secret}"
    source.write_text(json.dumps(row) + "\\n", encoding="utf-8")

    with _pytest().raises(ValueError, match="Sensitive-data scan blocked") as error:
        _sft_helpers()[1](source)

    assert secret not in str(error.value)


def test_sft_reader_scans_provenance_metadata_for_sensitive_values(tmp_path):
    source = tmp_path / "metadata-pii.jsonl"
    row = _record()
    row["source"] = "contact person@example.org"
    source.write_text(json.dumps(row) + "\\n", encoding="utf-8")

    with _pytest().raises(ValueError, match="Sensitive-data scan blocked"):
        _sft_helpers()[1](source)

