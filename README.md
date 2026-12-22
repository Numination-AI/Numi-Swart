---
license: apache-2.0
library_name: pytorch
pipeline_tag: text-generation
tags:
- from-scratch
- decoder-only
- byte-level
- numi-swart
---

# Numi-Swart

Numi-Swart is an open-source, decoder-only language-model project built from scratch for the Numination Coder ecosystem.

**Current status: research implementation.** This repository contains the model architecture, byte tokenizer, training pipeline, generation utilities, evaluation entry points, and tests. It does **not** contain pretrained weights. A randomly initialized model is not a useful coding assistant; useful capabilities require a lawful, documented corpus, substantial training, evaluation, and safety work.

## Design

- Decoder-only Transformer with causal self-attention, pre-normalization, GELU MLPs and learned positional embeddings.
- UTF-8 byte tokenizer (256 token IDs; no external tokenizer/model dependency).
- Configurable model sizes. The `medium` preset is 12 layers, 768 hidden dimensions, 12 attention heads and a 2,048-token context window (approximately 86M parameters; exact count is printed by the CLI).
- Training from randomly initialized weights using plain text files.
- Checkpoint save/load, text generation and validation loss evaluation.
- CPU-friendly tiny configuration for tests and smoke runs.

## Requirements

Python 3.10+ and PyTorch 2.2+. Install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick start

Create a UTF-8 text corpus with enough content for both training and validation sequences:

```bash
mkdir -p data
python - <<'PY'
from pathlib import Path
Path("data/sample.txt").write_text(
    ('def add(a, b):\\n    return a + b\\n\\n' * 100), encoding="utf-8"
)
PY
```

Run a short smoke training job (tiny model, not the medium preset):

```bash
numi-swart train --data data --output checkpoints/smoke --size tiny --steps 20 --batch-size 4
```

Generate:

```bash
numi-swart generate --checkpoint checkpoints/smoke/final.pt --prompt 'def hello' --max-new-tokens 40
```

Train the medium architecture only when adequate compute and a curated dataset are available:

```bash
numi-swart train --data /path/to/corpus --output checkpoints/medium --size medium
```

Training from scratch can be expensive. Start with a small, legally usable, high-quality dataset and measure validation loss before scaling. Do not put secrets, private repositories, personal data, or code without redistribution rights into a training corpus.

## Commands

- `numi-swart train`: train from random initialization.
- `numi-swart generate`: sample text from a checkpoint.
- `numi-swart evaluate`: calculate validation loss and perplexity.
- `numi-swart model-info`: print the selected architecture and parameter count.

## Data format

The trainer reads UTF-8 `.txt` files recursively. It splits the combined text into train/validation segments, encodes UTF-8 bytes and packs fixed-length sequences. The simple split is intended for experiments; production training should use deduplicated, provenance-tracked, contamination-checked datasets and document-level splits.

## Reproducibility

Set `--seed` for deterministic data ordering and initialization where supported. Save the CLI arguments and dataset manifest alongside each training run. Checkpoints include model configuration, optimizer state, step and RNG seed.

## License

Apache License 2.0. Dataset and dependency licenses remain separate; this license does not grant rights to third-party training data.

## Roadmap

1. Establish architecture and tests.
2. Add dataset manifests, provenance checks and robust evaluation.
3. Train a small baseline from scratch.
4. Benchmark code completion and repository-level tasks.
5. Scale model size only when compute and measured results justify it.
