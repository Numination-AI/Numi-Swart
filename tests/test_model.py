import torch
import pytest

from numi_swart.config import ModelConfig, get_config
from numi_swart.model import NumiSwartLM


def test_forward_and_loss_shapes():
    model = NumiSwartLM(get_config("tiny"))
    x = torch.randint(0, 256, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 256)
    assert loss is not None and torch.isfinite(loss)


def test_generation_appends_tokens():
    model = NumiSwartLM(get_config("tiny"))
    prompt = torch.tensor([[1, 2, 3]])
    result = model.generate(prompt, max_new_tokens=4, top_k=10)
    assert result.shape == (1, 7)


def test_rejects_invalid_head_dimensions():
    with pytest.raises(ValueError):
        ModelConfig(n_embd=65, n_head=4)


def test_rejects_context_overflow():
    model = NumiSwartLM(get_config("tiny"))
    with pytest.raises(ValueError):
        model(torch.ones((1, 65), dtype=torch.long))
