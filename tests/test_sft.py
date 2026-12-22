"""Tests for the lightweight SFT data preparation helpers."""

import json

import pytest

from ethe.training.sft import encode_conversations, read_sft_jsonl


class FakeTokenizer:
    def apply_chat_template(self, conversation, *, tokenize, add_generation_prompt):
        assert tokenize is True
        assert add_generation_prompt is False
        return list(range(1, len(conversation) * 4 + 1))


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
    assert len(read_sft_jsonl(source)) == 1


def test_rejects_empty_dataset(tmp_path):
    source = tmp_path / "empty.jsonl"
    source.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        read_sft_jsonl(source)


def test_rejects_invalid_message_shape(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text(json.dumps({"messages": [{"role": "user"}]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid messages"):
        read_sft_jsonl(source)


def test_rejects_non_object_final_message(tmp_path):
    source = tmp_path / "bad-final.jsonl"
    row = {"messages": [{"role": "user", "content": "Hi"}, None]}
    source.write_text(
        json.dumps(row) + "\\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="final message"):
        read_sft_jsonl(source)


def test_encodes_using_chat_template():
    result = encode_conversations([_record()], FakeTokenizer(), max_length=32)
    assert result == [{"input_ids": list(range(1, 9)), "labels": list(range(1, 9))}]


def test_truncates_to_max_length():
    result = encode_conversations([_record()], FakeTokenizer(), max_length=4)
    assert len(result[0]["input_ids"]) == 4
    assert result[0]["labels"] == result[0]["input_ids"]


def test_requires_reasonable_max_length():
    with pytest.raises(ValueError, match="at least 8"):
        encode_conversations([_record()], FakeTokenizer(), max_length=4)
