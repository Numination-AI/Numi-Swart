"""Evaluation helpers."""
import math
import torch

from numi_swart.data import get_batch
from numi_swart.model import NumiSwartLM


@torch.no_grad()
def estimate_loss(
    model: NumiSwartLM, tokens: torch.Tensor, batches: int = 20, batch_size: int = 8,
    device: torch.device | None = None,
) -> dict[str, float]:
    if batches <= 0:
        raise ValueError("batches must be positive.")
    target_device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    losses = []
    try:
        for _ in range(batches):
            x, y = get_batch(tokens, batch_size, model.config.block_size, target_device)
            _, loss = model(x, y)
            assert loss is not None
            losses.append(float(loss.item()))
    finally:
        model.train(was_training)
    mean_loss = sum(losses) / len(losses)
    return {"loss": mean_loss, "perplexity": math.exp(min(mean_loss, 20.0))}
