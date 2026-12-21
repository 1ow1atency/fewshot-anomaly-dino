"""Tests for :mod:`fsad.utils.seed`.

These run CPU-only and must stay fast: they are part of the smoke test that
gates every change.
"""

from __future__ import annotations

import os
import random

import pytest

from fsad.utils.seed import set_seed

np = pytest.importorskip("numpy")


def test_set_seed_returns_the_seed() -> None:
    assert set_seed(1234) == 1234


def test_python_random_is_reproducible() -> None:
    set_seed(0)
    first = [random.random() for _ in range(5)]
    set_seed(0)
    second = [random.random() for _ in range(5)]
    assert first == second


def test_different_seeds_give_different_streams() -> None:
    set_seed(0)
    first = [random.random() for _ in range(5)]
    set_seed(1)
    second = [random.random() for _ in range(5)]
    assert first != second


def test_numpy_is_reproducible() -> None:
    set_seed(7)
    first = np.random.rand(5)
    set_seed(7)
    second = np.random.rand(5)
    np.testing.assert_array_equal(first, second)


def test_torch_is_reproducible() -> None:
    torch = pytest.importorskip("torch")
    set_seed(11)
    first = torch.rand(5)
    set_seed(11)
    second = torch.rand(5)
    assert torch.equal(first, second)


def test_torch_cuda_is_reproducible() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device available")
    set_seed(13)
    first = torch.rand(5, device="cuda")
    set_seed(13)
    second = torch.rand(5, device="cuda")
    assert torch.equal(first, second)


def test_sets_pythonhashseed() -> None:
    set_seed(42)
    assert os.environ["PYTHONHASHSEED"] == "42"


def test_deterministic_flag_is_accepted() -> None:
    pytest.importorskip("torch")
    assert set_seed(3, deterministic=True) == 3


@pytest.mark.parametrize("bad", [-1, 2**32, 2**64])
def test_rejects_out_of_range_seeds(bad: int) -> None:
    with pytest.raises(ValueError):
        set_seed(bad)


@pytest.mark.parametrize("bad", ["0", 1.0, None, True])
def test_rejects_non_int_seeds(bad: object) -> None:
    with pytest.raises(TypeError):
        set_seed(bad)  # type: ignore[arg-type]
