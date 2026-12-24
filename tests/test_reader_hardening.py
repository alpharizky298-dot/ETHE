"""Regression tests for strict generic dataset input validation."""

import json

import pytest

from ethe.data.pipeline import prepare_dataset
from ethe.data.readers import read_records


def test_jsonl_reader_rejects_duplicate_object_keys(tmp_path):
    source = tmp_path / "duplicate.jsonl"
    source.write_text('{"text":"first","text":"second"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate JSON key"):
        list(read_records(source))


def test_csv_reader_rejects_duplicate_headers(tmp_path):
    source = tmp_path / "duplicate.csv"
    source.write_text("text,license,license\nhello,MIT,Apache-2.0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate column names"):
        list(read_records(source))


def test_csv_reader_rejects_rows_with_extra_fields(tmp_path):
    source = tmp_path / "extra.csv"
    source.write_text("text,license\nhello,MIT,unexpected\n", encoding="utf-8")

    with pytest.raises(ValueError, match="extra fields"):
        list(read_records(source))


@pytest.mark.parametrize("record_id", [1, True, [], {}])
def test_jsonl_reader_rejects_non_string_ids(tmp_path, record_id):
    source = tmp_path / "bad-id.jsonl"
    source.write_text(
        json.dumps({"text": "hello", "id": record_id}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="id must be a string"):
        list(read_records(source))


@pytest.mark.parametrize("text_column", ["", "  ", None])
def test_reader_rejects_invalid_text_column(tmp_path, text_column):
    source = tmp_path / "input.jsonl"
    source.write_text('{"text":"hello"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="text_column"):
        list(read_records(source, text_column=text_column))


@pytest.mark.parametrize(
    "license_value",
    [
        "N/A", "not provided", "missing metadata", "unknown license",
        "TBD - MIT", "no license (pending)",
    ],
)
def test_generic_pipeline_counts_license_placeholders(tmp_path, license_value):
    source = tmp_path / "input.jsonl"
    rows = [
        {"text": f"sample {index}", "source": "test corpus", "license": license_value}
        for index in range(3)
    ]
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no explicit license"):
        prepare_dataset(source, tmp_path / "out", require_license=True)


@pytest.mark.parametrize(
    "license_value",
    [
        "REVIEW_REQUIRED:MIT", "UNREVIEWED:CC-BY-4.0",
        "pending-review: Apache-2.0", "license_review_pending",
        "MIT - REVIEW_REQUIRED", "Apache-2.0 (needs review)",
        "CC-BY-4.0 / pending review",
    ],
)
def test_generic_pipeline_rejects_unreviewed_licenses_even_without_required_flag(
    tmp_path, license_value
):
    source = tmp_path / "input.jsonl"
    rows = [
        {"text": f"sample {index}", "source": "test corpus", "license": "MIT"}
        for index in range(3)
    ]
    rows[0]["license"] = license_value
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unreviewed license metadata"):
        prepare_dataset(source, tmp_path / "out", require_license=False)


def test_generic_pipeline_refuses_to_overwrite_existing_outputs(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("one\ntwo\nthree\n", encoding="utf-8")
    output = tmp_path / "out"
    output.mkdir()
    protected = output / "train.jsonl"
    protected.write_text("keep this", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare_dataset(source, output)

    assert protected.read_text(encoding="utf-8") == "keep this"


def test_generic_pipeline_refuses_output_that_would_overwrite_input(tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    source = output / "train.jsonl"
    source.write_text("one\ntwo\nthree\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must not overwrite the input"):
        prepare_dataset(source, output)


def test_generic_pipeline_checks_input_output_collision_before_reading(tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    source = output / "train.jsonl"
    source.write_text("this is deliberately not valid JSONL", encoding="utf-8")

    with pytest.raises(ValueError, match="must not overwrite the input"):
        prepare_dataset(source, output)
