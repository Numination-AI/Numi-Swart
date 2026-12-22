# Numi-Swart architecture

## Product identity

Numi-Swart is a native Rust model project, not an API wrapper. The target is a decoder-only Transformer with its own Unigram tokenizer, Rust training pipeline, weights, inference runtime, hybrid memory, reasoning controller, and optional tools.

Hugging Face is the initial model distribution and artifact provider. It is not a permanent inference dependency: the model must be loadable from local weights without calling a hosted inference API.

## Language policy

- All executable source, tests, examples, build logic, and runtime tooling in this repository must be Rust.
- No Python runtime, Python packages, Python scripts, Python test harnesses, or Python build dependencies are accepted.
- JSON remains the configuration and data format; Markdown remains documentation.
- Model weights and tokenizer artifacts are data, not executable Python components.
- Do not disguise Python files as Rust with Linguist overrides. Remove or port real Python source instead.

## Chosen decisions

- Language: Rust, edition 2024.
- Neural architecture: decoder-only Transformer.
- Initial neural engine: Candle, behind the optional `candle-engine` feature.
- Tokenization: Unigram; runtime loads Hugging Face tokenizer JSON.
- Provider: Hugging Face Hub only in the initial integration.
- Memory: SQLite persistence with lexical scoring plus optional cosine similarity over supplied embeddings.
- API: Axum on Tokio; streaming will be connected when generation exists.
- Configuration: JSON files with environment overrides for host, port, and config path.
- Vision: reserved, disabled, and without image/OCR dependencies in the initial build.
- Reasoning: task-contract preservation, evidence-backed hypotheses, alternative action ranking, bounded tool use, approval gates, independent verification, and verified episodic lessons.

## Workspace boundaries

    Numi-Swart/
    ├── Cargo.toml
    ├── config/
    ├── assets/
    ├── src/
    │   ├── api/
    │   ├── brain/
    │   ├── config/
    │   ├── core/
    │   ├── model/
    │   ├── perception/
    │   ├── providers/
    │   ├── tools/
    │   └── training/
    ├── crates/
    │   ├── numi-memory/
    │   └── numi-tokenizer/
    └── tests/

- `numi-tokenizer`: validates, loads, encodes, and decodes Unigram tokenizer files. The Rust training configuration exists, but the actual Unigram training loop is still pending.
- `numi-memory`: SQLite storage, CRUD, lexical ranking, embedding persistence, cosine similarity, and hybrid ranking.
- `src/model`: Transformer configuration, weight manifest, and generation-backend contract. A complete Candle decoder and weight loader are still pending.
- `src/providers/huggingface`: repository identity and future Hub download/cache integration.
- `src/brain`: structured reasoning runtime, intent contract, beliefs, action ranking, tool authorization, bounded execution, verification, and memory adapter.
- `src/core`: conversation context and orchestration boundary.
- `src/api`: health and model metadata endpoints. Generation and SSE routes must not report success until a backend is loaded.
- `src/training`: Rust-native training environments and data-generation components.

## Runtime dependencies

| Crate | Purpose | Build policy |
|---|---|---|
| `serde`, `serde_json` | JSON configuration and serialization | Core |
| `thiserror` | Typed errors | Core |
| `tracing`, `tracing-subscriber` | Diagnostics | Core |
| `axum`, `tokio` | HTTP API and async runtime | `api` feature |
| `tokenizers` | Unigram tokenizer runtime | Tokenizer crate |
| `rusqlite` | SQLite local memory | Memory crate |
| `uuid` | Memory identifiers | Memory crate |
| `hf-hub` | Hugging Face downloads | `huggingface` feature |
| `candle-core`, `candle-nn`, `candle-transformers` | Tensor and neural backend | `candle-engine` feature |
| `safetensors` | Tensor weight format | `candle-engine` feature |
| `tempfile` | Isolated tests | Development only |

Hugging Face and Candle dependencies are feature-gated so basic API, tokenizer, and memory checks do not compile the full neural engine.

## Memory design

Each record stores an ID, content, category, timestamps, and an optional embedding vector. Retrieval combines lexical term overlap with cosine similarity when both query and stored embeddings have compatible dimensions. Embeddings are not fabricated by the memory crate: an embedding component must provide them. SQLite remains the source of truth; a dedicated vector index can be added if scanning becomes expensive.

## Storage policy

- Source code and small configuration files: this repository.
- Tokenizer metadata/vocabulary: repository when reasonably sized.
- Large model weights: Hugging Face storage or an external synced directory such as OneDrive.
- Local memory: SQLite under `data/`.
- Tokens and credentials: environment variables only; never commit them.
- Large binary weight formats are excluded from Git.

OneDrive is a storage/synchronization target, not a compute backend. A synced directory can be selected with `model.weights_dir`.

## API currently implemented

- `GET /health` reports that the HTTP process is alive; `model_loaded` remains false until a backend is integrated.
- `GET /v1/models` reports configured model metadata and loaded=false.

Chat completion, generation, and SSE streaming are intentionally not exposed yet. Adding those routes before a real inference backend exists would create a fake API contract.

## Migration status

The main branch contains Rust source, Rust tests, Rust examples, and Cargo manifests. No Python source or Python package manifest is part of the current workspace. Historical commits may still contain the earlier implementation, but the active branch is Rust-only.

## Implementation order

1. Complete the native Rust Unigram training loop and add round-trip, determinism, Unicode, and serialization tests.
2. Complete memory retrieval integration with an actual embedding provider and corruption-handling tests.
3. Freeze model configuration and the tokenizer/weight manifest.
4. Implement Candle model loading and local autoregressive inference.
5. Add Hugging Face downloads, cache, integrity checks, and offline local loading.
6. Connect the Brain runtime to the loaded decoder, memory embeddings, and concrete authorized tool implementations.
7. Add chat and SSE API routes backed by real inference.
8. Add resource benchmarks and training/evaluation datasets; keep vision disabled until separately designed.

## Rust-only checks

Before merging changes, inspect tracked files for Python source and manifests, then run:

    cargo fmt --all -- --check
    cargo test --workspace
    cargo clippy --workspace --all-targets --all-features -- -D warnings

These checks must run in a Rust toolchain environment. Do not add a Python fallback to make a build pass.
