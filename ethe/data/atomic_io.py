"""Crash-safe atomic text-file publication helpers."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TextIO


def atomic_write(path: str | Path, writer: Callable[[TextIO], None]) -> None:
    """Write through a sibling temporary file, then atomically replace path.

    The temporary file is created in the destination directory so os.replace()
    stays on the same filesystem. A failed write leaves the previous destination
    untouched and removes the temporary file where possible.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = handle.name
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass


def atomic_write_text(path: str | Path, content: str) -> None:
    """Atomically publish a complete UTF-8 text payload."""
    atomic_write(path, lambda handle: handle.write(content))
