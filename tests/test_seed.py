from ethe.utils.seed import set_seed


def test_set_seed_accepts_non_negative_integer():
    set_seed(42)


def test_set_seed_rejects_negative_integer():
    import pytest

    with pytest.raises(ValueError, match="non-negative"):
        set_seed(-1)
