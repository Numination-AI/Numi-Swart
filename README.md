# Numi-Swart

Numi-Swart is an experimental decoder-only language model built **from random initialization** in Rust with Candle. It is not a fine-tune of Qwen, Llama, Gemma, or another pretrained model.

The current training target is a single shared **English–Spanish** model, using one Unigram tokenizer for both languages.

## Current state

- Scratch Transformer implementation and local inference.
- Shared Unigram tokenizer with dedicated unknown, beginning, end and padding tokens.
- Legacy in-memory trainer retained for small experiments.
- New streaming bilingual pretrainer for large text corpora; reads one document at a time and periodically writes resumable checkpoints.
- GitHub Actions build and test workflow.
- Hugging Face model repository: https://huggingface.co/Chikng/Numi-Swart

**Important:** source code is not a trained model. No trained weights are claimed until a real checkpoint has been produced, loaded and evaluated. A pretraining checkpoint alone is not a polished chat assistant; supervised conversation fine-tuning and held-out evaluation are separate stages.

## One-cell Google Colab setup

Use a Colab GPU runtime (Tesla T4 is supported by the intended configuration), then run this single cell:

```python
from google.colab import drive
if not os.path.isdir("/content/drive/MyDrive"):
    drive.mount("/content/drive")

import subprocess, os
repo = "/content/Numi-Swart"
if not os.path.isdir(repo):
    subprocess.run(["git", "clone", "https://github.com/Numination-AI/Numi-Swart.git", repo], check=True)
else:
    subprocess.run(["git", "-C", repo, "pull", "--ff-only", "origin", "main"], check=True)

os.chdir(repo)
subprocess.run(["pip", "install", "-q", "datasets"], check=True)
subprocess.run(["python", "scripts/colab_bilingual.py"], check=True)
```

The script streams English from `HuggingFaceFW/fineweb` (`sample-10BT`) and Spanish from `epfml/FineWeb2-HQ-Plus` (`spa_Latn`). It filters documents and writes approximately 5 GiB of text per language to the Colab runtime, then compiles and runs the Rust streaming trainer with a 128-document shuffle buffer, a 4 MiB tokenizer sample per language, a 512-token context and one Cargo build job by default. The shared checkpoint is stored in:

```text
MyDrive/Numi-Swart/checkpoint/
```

The checkpoint directory includes `model.safetensors`, `config.json`, `tokenizer.json`, `training_state.json` and `training_manifest.json`. Rerunning the cell reuses completed corpora and resumes from the last saved weights. It replays previously consumed windows to restore the corpus cursor. AdamW optimizer moments are not currently persisted, so optimizer state restarts after a Colab interruption.

Optional environment variables, set before running the script:

- `NUMI_CORPUS_GB=5`: text target per language.
- `NUMI_STEPS=50000`: updates in this Colab session.
- `NUMI_CHECKPOINT_EVERY=1000`: checkpoint interval.
- `NUMI_CONTEXT=512`: sequence context.

The 5 GiB per language setting is a corpus-download target, **not a guarantee that all 10 GiB will be processed in one Colab session**. Training throughput depends on the actual GPU runtime. The default corpus directory is temporary `/content`; set `NUMI_CORPUS_DIR=/content/drive/MyDrive/Numi-Swart/corpora` before running to preserve the two corpora across complete runtime resets (requires about 10 GiB of Drive space). The script does not promise that a free T4 can finish the full corpus or reach production quality in one run.

## Data sources and attribution

- English: [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb), ODC-By 1.0.
- Spanish: [FineWeb2-HQ-Plus](https://huggingface.co/datasets/epfml/FineWeb2-HQ-Plus), ODC-By 1.0; Common Crawl terms also apply.

The dataset cards warn that web-derived corpora may contain personal information and require additional filtering. The Colab script rejects documents with common email/IP patterns and malformed replacement characters, but this is not a complete privacy or safety filter. Review dataset terms and preserve attribution before redistributing derived data or weights.

## Training stages

1. **Pretraining:** next-token learning from balanced English and Spanish text. This teaches language patterns; it does not by itself teach reliable assistant behavior.
2. **Supervised fine-tuning (SFT):** a separate, bilingual ChatML conversation corpus with verified source licensing. Do not mix SFT conversations into raw-text pretraining. Candidate sources and licensing filters are documented in [docs/SFT_DATASETS.md](docs/SFT_DATASETS.md).
3. **Evaluation:** separate English and Spanish held-out tests for comprehension, writing, factuality, code and instruction following.

The current one-cell workflow performs stage 1 and creates a resumable pretraining checkpoint. It does not fabricate SFT data or label a pretraining-only checkpoint as chat-ready.

## Development

```bash
cargo check --workspace --all-targets --features candle-engine
cargo test --workspace --all-targets --features candle-engine
```

For the original small-corpus trainer and model architecture, see [docs/TRAIN_FROM_SCRATCH.md](docs/TRAIN_FROM_SCRATCH.md). For the large bilingual corpus workflow, see [examples/train_bilingual_streaming.rs](examples/train_bilingual_streaming.rs) and [scripts/colab_bilingual.py](scripts/colab_bilingual.py).

## License

Apache-2.0 for the Numi-Swart source code. Dataset licenses and terms remain separate.
