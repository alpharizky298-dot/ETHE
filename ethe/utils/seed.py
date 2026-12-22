"""Reproducibility helpers."""

import random

try:
    import torch
except ImportError:  # pragma: no cover - exercised in minimal environments
    torch = None


def set_seed(seed: int = 42) -> None:
    """Set Python and, when available, PyTorch random seeds."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
