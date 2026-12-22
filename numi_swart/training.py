"""Minimal training loop for experiments from random initialization."""
from pathlib import Path
import torch

from numi_swart.checkpoint import save_checkpoint
from numi_swart.config import ModelConfig
from numi_swart.data import get_batch
from numi_swart.model import NumiSwartLM


def train_model(
    train_tokens: torch.Tensor, val_tokens: torch.Tensor, config: ModelConfig,
    output_dir: str | Path, steps: int = 1000, batch_size: int = 16,
    learning_rate: float = 3e-4, seed: int = 42, eval_interval: int = 100,
    device: str | None = None,
) -> NumiSwartLM:
    if steps <= 0 or eval_interval <= 0:
        raise ValueError("steps and eval_interval must be positive.")
    torch.manual_seed(seed)
    chosen_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = NumiSwartLM(config).to(chosen_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    for step in range(1, steps + 1):
        model.train()
        x, y = get_batch(train_tokens, batch_size, config.block_size, chosen_device)
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % eval_interval == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_tokens, batch_size, config.block_size, chosen_device)
                _, val_loss = model(vx, vy)
            print(f"step {step:>6}/{steps} train_loss={loss.item():.4f} val_loss={val_loss.item():.4f}")
            save_checkpoint(output / "latest.pt", model, optimizer, step, seed)

    save_checkpoint(output / "final.pt", model, optimizer, steps, seed)
    return model
