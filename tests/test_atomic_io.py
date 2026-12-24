"""Tests for crash-safe atomic dataset file publication."""

from pathlib import Path

import pytest

from ethe.data.atomic_io import atomic_write, atomic_write_text


def test_atomic_write_text_publishes_complete_content(tmp_path):
    destination = tmp_path / "manifest.json"

    atomic_write_text(destination, '{"complete": true}\n')

    assert destination.read_text(encoding="utf-8") == '{"complete": true}\n'
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_write_preserves_previous_file_when_writer_fails(tmp_path):
    destination = tmp_path / "train.jsonl"
    destination.write_text('{"old": true}\n', encoding="utf-8")

    def fail_after_partial_write(handle):
        handle.write('{"new": ')
        raise RuntimeError("simulated interrupted write")

    with pytest.raises(RuntimeError, match="simulated interrupted write"):
        atomic_write(destination, fail_after_partial_write)

    assert destination.read_text(encoding="utf-8") == '{"old": true}\n'
    assert list(tmp_path.iterdir()) == [destination]


def test_atomic_write_replaces_symlink_without_touching_target(tmp_path):
    target = tmp_path / "protected.txt"
    target.write_text("protected", encoding="utf-8")
    destination = tmp_path / "output.txt"
    destination.symlink_to(target)

    atomic_write_text(destination, "published")

    assert not destination.is_symlink()
    assert destination.read_text(encoding="utf-8") == "published"
    assert target.read_text(encoding="utf-8") == "protected"
