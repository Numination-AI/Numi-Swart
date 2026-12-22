import pytest
import torch

from numi_swart.data import get_batch, split_tokens
from numi_swart.tokenizer import ByteTokenizer


def test_utf8_round_trip():
    tokenizer = ByteTokenizer()
    value = "Numi-Swart: código 🧠"
    assert tokenizer.decode(tokenizer.encode(value)) == value


def test_split_and_batch_shapes():
    train, val = split_tokens(list(range(100)), 0.2)
    x, y = get_batch(train, 4, 8, torch.device("cpu"))
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert val.numel() == 20


def test_small_corpus_rejected():
    with pytest.raises(ValueError):
        split_tokens([1, 2, 3])
