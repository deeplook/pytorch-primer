"""Boundary cases for next-token batch sampling."""

import pytest
import torch
from _common import get_batch


def test_single_valid_window() -> None:
    x, y = get_batch(torch.arange(4), block_size=3, batch_size=2)
    assert x.tolist() == [[0, 1, 2], [0, 1, 2]]
    assert y.tolist() == [[1, 2, 3], [1, 2, 3]]


def test_last_valid_window_is_sampled() -> None:
    x, y = get_batch(
        torch.arange(5), 3, 100, generator=torch.Generator().manual_seed(0)
    )
    assert set(x[:, 0].tolist()) == {0, 1}
    assert torch.equal(y, x + 1)


@pytest.mark.parametrize("length", [0, 2, 3])
def test_insufficient_data(length: int) -> None:
    with pytest.raises(ValueError, match=r"block_size \+ 1"):
        get_batch(torch.arange(length), block_size=3, batch_size=1)
