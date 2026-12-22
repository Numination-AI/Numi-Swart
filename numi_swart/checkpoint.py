"""Safe-ish local checkpoint helpers (load only trusted checkpoint files)."""
from pathlib import Path
import torch

from numi_swart.config import ModelConfig
from numi_swart.model import NumiSwartLM


def save_checkpoint(path: str | Path, model: NumiSwartLM, optimizer=None, step: int = 0, seed: int = 0) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": model.config.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "seed": seed,
    }
    torch.save(payload, destination)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[NumiSwartLM, dict]:
    # Checkpoints are pickle-based; only load files from a trusted source.
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    config = ModelConfig.from_dict(payload["config"])
    model = NumiSwartLM(config).to(device)
    model.load_state_dict(payload["model"])
    return model, payload
