# Local inference only

Numi-Swart does not call hosted inference providers and does not download model
weights at runtime. API handlers, CLI generation, perception, and model loading
operate on local files and in-process Rust backends only.

## Local text checkpoint

Place these files in `./assets/models/` or set `NUMI_MODEL_DIR` to another
local directory:

- `config.json`
- `tokenizer.json` with a Unigram model
- `model.safetensors`, or indexed shards declared in
  `model.safetensors.index.json`

The Candle backend currently supports LLaMA-compatible decoder checkpoints with
Safetensors. It does not load arbitrary Transformer architectures, BPE
tokenizers, GGUF, or quantized checkpoints.

```sh
NUMI_MODEL_DIR=./assets/models NUMI_MAX_NEW_TOKENS=128 \
  cargo run --release --features candle-engine --bin numi-generate -- "Explain a Rust iterator"
```

`NUMI_DTYPE` accepts `f32`, `f16`, or `bf16`. CPU inference defaults to
`f32`. Weights remain resident in memory and a per-request KV cache is used.

## Local perception

Images and screen captures are decoded locally. Without a registered semantic
checkpoint, Numi-Swart returns measured pixel statistics and explicitly reports
that object recognition and OCR were not performed. Register a local
`LocalPerceptionModel` implementation to add semantic vision, OCR, audio,
video, or document understanding.

There is no HTTP inference client, hosted provider adapter, credential-based
fallback, or automatic model download path in the runtime.
