"""Deterministic train/validation/test splitting."""

import math
import random
from collections.abc import Sequence
from typing import TypeVar

T = TypeVar("T")


def _split_counts(
    total: int, ratios: tuple[float, float, float]
) -> tuple[int, int, int]:
    if total < 3:
        raise ValueError("at least 3 unique records are required for non-empty splits")
    if any(
        isinstance(ratio, bool)
        or not isinstance(ratio, (int, float))
        or not math.isfinite(ratio)
        or ratio <= 0.0
        or ratio >= 1.0
        for ratio in ratios
    ):
        raise ValueError("split ratios must be finite numbers between 0 and 1")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1.0")
    raw = [total * ratio for ratio in ratios]
    counts = [int(value) for value in raw]
    remainder = total - sum(counts)
    order = sorted(range(3), key=lambda index: raw[index] - counts[index], reverse=True)
    for index in order[:remainder]:
        counts[index] += 1
    for empty_index in [index for index, count in enumerate(counts) if count == 0]:
        donor_index = max(range(3), key=lambda index: counts[index])
        if counts[donor_index] <= 1:
            raise ValueError("not enough records to create three non-empty splits")
        counts[donor_index] -= 1
        counts[empty_index] += 1
    return counts[0], counts[1], counts[2]


def split_records(
    records: Sequence[T],
    *,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[T], list[T], list[T]]:
    """Shuffle with a local seeded RNG and return three non-empty partitions."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    counts = _split_counts(
        len(records), (train_ratio, validation_ratio, test_ratio)
    )
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    train_end = counts[0]
    validation_end = train_end + counts[1]
    return (
        shuffled[:train_end],
        shuffled[train_end:validation_end],
        shuffled[validation_end:],
    )
