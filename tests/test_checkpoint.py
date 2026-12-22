import torch

from numi_swart.checkpoint import load_checkpoint, save_checkpoint
from numi_swart.config import get_config
from numi_swart.model import NumiSwartLM


def test_checkpoint_round_trip(tmp_path):
    model = NumiSwartLM(get_config("tiny"))
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, step=7, seed=123)
    loaded, metadata = load_checkpoint(path)
    assert metadata["step"] == 7
    assert metadata["seed"] == 123
    assert loaded.config == model.config
    for left, right in zip(model.parameters(), loaded.parameters()):
        assert torch.equal(left, right)
