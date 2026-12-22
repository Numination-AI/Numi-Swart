# Local inference

Numi-Swart now has an optional Candle backend for LLaMA-compatible decoder
checkpoints. It loads Hugging Face safetensors, loads the checkpoint's native
Unigram tokenizer, and generates autoregressively with a per-request KV cache.

## Required checkpoint

The checkpoint must contain:

- config.json
- tokenizer.json whose model type is Unigram
- model.safetensors, or indexed shards described by model.safetensors.index.json

The config and weights must describe a LLaMA-compatible model. This first
backend does not load arbitrary Transformer architectures, BPE tokenizers,
GGUF, or quantized checkpoints.

The current Chikng/Numi-Swart Hugging Face repository is the source-code
repository and does not contain the required checkpoint files. Upload a real
checkpoint to a model repository or place the files in a local model directory
before running inference.

## Run from a local checkpoint

    NUMI_MODEL_DIR=/path/to/checkpoint NUMI_MAX_NEW_TOKENS=128 \
      cargo run --release --features candle-engine --bin numi-generate -- "Explain a Rust iterator"

## Download from Hugging Face

    NUMI_MODEL_REPO=owner/model NUMI_MODEL_REVISION=main \
      HF_TOKEN=your_token_if_the_repo_is_private \
      cargo run --release --features candle-engine --bin numi-generate -- "Write a Rust function"

HF_HUB_CACHE can override the Hugging Face cache location. NUMI_DTYPE accepts
f32, f16, or bf16; CPU inference defaults to f32. NUMI_MAX_NEW_TOKENS defaults
to 128. The generation strategy is deterministic greedy decoding.

Model weights remain resident in memory. The KV cache is allocated per request,
so separate generations do not reuse each other's attention state. This backend
is CPU-only in the current build; large checkpoints need substantially more
RAM than small development machines provide.
