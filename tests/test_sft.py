"""Tests for the lightweight SFT data preparation helpers."""

import json

import pytest


def _sft_helpers():
    from ethe.training.sft import encode_conversations, read_sft_jsonl

    return encode_conversations, read_sft_jsonl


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
            "assistant_masks": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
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
    _, read_sft_jsonl = _sft_helpers()
    assert len(_sft_helpers()[1](source)) == 1


def test_rejects_empty_dataset(tmp_path):
    source = tmp_path / "empty.jsonl"
    source.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        _sft_helpers()[1](source)


def test_rejects_invalid_message_shape(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text(
        json.dumps({"messages": [{"role": "user"}]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid messages"):
        _sft_helpers()[1](source)


def test_rejects_non_object_final_message(tmp_path):
    source = tmp_path / "bad-final.jsonl"
    row = {"messages": [{"role": "user", "content": "Hi"}, None]}
    source.write_text(
        json.dumps(row) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="final message"):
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


def test_truncates_inputs_and_assistant_mask_together():
    encode_conversations, _ = _sft_helpers()
    result = encode_conversations([_record()], FakeTokenizer(), max_length=8)
    assert result[0]["input_ids"] == list(range(1, 9))
    assert result[0]["labels"] == [-100, -100, -100, -100, 5, 6, 7, 8]


def test_rejects_when_truncation_removes_all_assistant_tokens():
    with pytest.raises(ValueError, match="no assistant tokens"):
        _sft_helpers()[0]([_record()], FakeTokenizer(), max_length=4)


def test_rejects_template_without_expected_qwen_branches():
    tokenizer = FakeTokenizer()
    tokenizer.chat_template = "not a supported template"
    with pytest.raises(ValueError, match="unsupported chat template"):
        _sft_helpers()[0]([_record()], tokenizer, max_length=32)


def test_requires_reasonable_max_length():
    with pytest.raises(ValueError, match="at least 8"):
        _sft_helpers()[0]([_record()], FakeTokenizer(), max_length=4)
