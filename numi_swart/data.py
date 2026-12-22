"""Text corpus loading and fixed-length next-token batches."""
from pathlib import Path
import torch


def load_text_files(directory: str | Path) -> str:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root}")
    files = sorted(root.rglob("*.txt"))
    if not files:
        raise ValueError(f"No .txt files found under {root}")
    return "\n\n".join(path.read_text(encoding="utf-8") for path in files)


def split_tokens(tokens: list[int], validation_fraction: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if len(tokens) < 4:
        raise ValueError("Corpus is too small; provide at least four UTF-8 bytes.")
    split = max(1, min(len(tokens) - 1, int(len(tokens) * (1 - validation_fraction))))
    return torch.tensor(tokens[:split], dtype=torch.long), torch.tensor(tokens[split:], dtype=torch.long)


def get_batch(
    tokens: torch.Tensor, batch_size: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if batch_size <= 0 or block_size <= 0:
        raise ValueError("batch_size and block_size must be positive.")
    if tokens.numel() <= block_size:
        raise ValueError("Not enough tokens for one training sequence.")
    starts = torch.randint(0, tokens.numel() - block_size, (batch_size,))
    x = torch.stack([tokens[i:i + block_size] for i in starts])
    y = torch.stack([tokens[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)
