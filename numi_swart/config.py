"""Model configuration and named architecture presets."""
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 256
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 256
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size != 256:
            raise ValueError("The built-in UTF-8 byte tokenizer requires vocab_size=256.")
        if min(self.block_size, self.n_layer, self.n_head, self.n_embd) <= 0:
            raise ValueError("Model dimensions must be positive.")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        return cls(**values)


PRESETS = {
    "tiny": dict(block_size=64, n_layer=2, n_head=2, n_embd=64, dropout=0.0),
    "small": dict(block_size=512, n_layer=6, n_head=6, n_embd=384, dropout=0.1),
    "medium": dict(block_size=2048, n_layer=12, n_head=12, n_embd=768, dropout=0.1),
}


def get_config(size: str, **overrides: Any) -> ModelConfig:
    if size not in PRESETS:
        raise ValueError(f"Unknown size {size!r}; choose one of {', '.join(PRESETS)}.")
    values = {**PRESETS[size], **overrides}
    return ModelConfig(**values)
