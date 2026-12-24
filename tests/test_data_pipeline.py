"""Tests for ETHE's dataset preparation pipeline."""

import json

import pytest

from ethe.data.pipeline import prepare_dataset
from ethe.data.readers import read_records
from ethe.data.splitting import split_records


def test_txt_pipeline_cleans_deduplicates_and_splits(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text(
        "  alpha   beta  \n\nalpha beta\ngamma\ndelta\nepsilon\n",
        encoding="utf-8",
    )
    output = tmp_path / "processed"
    manifest = prepare_dataset(source, output, seed=7)

    assert manifest["counts"]["raw"] == 6
    assert manifest["counts"]["removed_empty"] == 1
    assert manifest["counts"]["removed_duplicates"] == 1
    assert manifest["counts"]["unique"] == 4
    assert sum(
        manifest["counts"][name] for name in ("train", "validation", "test")
    ) == 4
    assert all(
        (output / f"{name}.jsonl").is_file()
        for name in ("train", "validation", "test")
    )
    assert json.loads((output / "manifest.json").read_text())["seed"] == 7


def test_jsonl_reader_preserves_provenance(tmp_path):
    source = tmp_path / "records.jsonl"
    source.write_text(
        '{"text":"hello","source":"dataset-a","license":"CC-BY-4.0","id":"x1"}\n',
        encoding="utf-8",
    )
    record = next(read_records(source))
    assert record.text == "hello"
    assert record.source == "dataset-a"
    assert record.license == "CC-BY-4.0"
    assert record.record_id == "x1"


def test_csv_reader_supports_custom_text_column(tmp_path):
    source = tmp_path / "records.csv"
    source.write_text(
        "content,source,license\nhello,source-a,MIT\n",
        encoding="utf-8",
    )
    record = next(read_records(source, text_column="content"))
    assert record.text == "hello"
    assert record.license == "MIT"


def test_pipeline_can_require_license_metadata(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("one\ntwo\nthree\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no explicit license"):
        prepare_dataset(source, tmp_path / "out", require_license=True)


def test_split_is_deterministic_and_non_empty():
    records = list(range(12))
    first = split_records(records, seed=123)
    second = split_records(records, seed=123)
    assert first == second
    assert all(first)
    assert sorted(first[0] + first[1] + first[2]) == records


def test_split_rejects_too_few_records():
    with pytest.raises(ValueError, match="at least 3"):
        split_records([1, 2])


def test_pipeline_rejects_malformed_jsonl(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text('{"text": "valid"}\nnot-json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        list(read_records(source))

@pytest.mark.parametrize(
    "ratios",
    [
        (float("nan"), 0.1, 0.1),
        (float("inf"), 0.1, 0.1),
        (0.8, float("-inf"), 0.1),
        (True, 0.1, 0.1),
    ],
)
def test_split_rejects_non_finite_or_non_numeric_ratios(ratios):
    with pytest.raises(ValueError, match="finite numbers"):
        split_records(
            list(range(12)),
            train_ratio=ratios[0],
            validation_ratio=ratios[1],
            test_ratio=ratios[2],
        )


def test_split_rejects_non_integer_seed():
    with pytest.raises(ValueError, match="seed must be an integer"):
        split_records(list(range(12)), seed=1.5)


def test_text_reader_does_not_invent_source_from_filename(tmp_path):
    source = tmp_path / "trusted-looking-source.txt"
    source.write_text("sample\n", encoding="utf-8")
    record = next(read_records(source))
    assert record.source == "unknown"
    assert record.license == "unspecified"


def test_jsonl_reader_does_not_invent_source_from_filename(tmp_path):
    source = tmp_path / "trusted-looking-source.jsonl"
    source.write_text('{"text":"sample"}\n', encoding="utf-8")
    record = next(read_records(source))
    assert record.source == "unknown"


def test_generic_pipeline_rejects_duplicate_text_with_conflicting_provenance(tmp_path):
    source = tmp_path / "conflicting.jsonl"
    rows = [
        {"text": f"sample {index}", "source": "source-a", "license": "MIT"}
        for index in range(3)
    ]
    rows.append({"text": "sample 0", "source": "source-b", "license": "Apache-2.0"})
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate text has conflicting provenance"):
        prepare_dataset(source, tmp_path / "out")



def test_jsonl_reader_rejects_oversized_record(tmp_path):
    from ethe.data.readers import MAX_RECORD_BYTES

    source = tmp_path / "oversized.jsonl"
    source.write_text("x" * (MAX_RECORD_BYTES + 1) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="record exceeds"):
        list(read_records(source))


def test_txt_reader_rejects_oversized_text(tmp_path):
    from ethe.data.readers import MAX_TEXT_CHARS

    source = tmp_path / "oversized.txt"
    source.write_text("x" * (MAX_TEXT_CHARS + 1) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="text exceeds"):
        list(read_records(source))


def test_generic_pipeline_blocks_email_and_does_not_write_outputs(tmp_path):
    source = tmp_path / "sensitive.txt"
    source.write_text(
        "alpha\\ncontact person@example.org\\ngamma\\ndelta\\n",
        encoding="utf-8",
    )
    output = tmp_path / "out"

    with pytest.raises(ValueError, match="Sensitive-data scan blocked") as error:
        prepare_dataset(source, output)

    assert "person@example.org" not in str(error.value)
    assert not output.exists()
