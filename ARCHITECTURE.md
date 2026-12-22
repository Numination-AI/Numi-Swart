# Numi-Swart architecture

## Product identity

Numi-Swart is a model project, not only an API wrapper. The target is a decoder-only Transformer with its own tokenizer, training path, weights, inference runtime, memory, and optional tools.

Hugging Face is the initial model distribution and artifact provider. It is not a permanent inference dependency: the model must be loadable from local weights without calling a hosted inference API.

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
- Reasoning: independent structured modules for planning, decisions, confidence estimates, and output validation.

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
    │   └── tools/
    ├── crates/
    │   ├── numi-memory/
    │   └── numi-tokenizer/
    └── tests/

- `numi-tokenizer`: validates, loads, encodes, and decodes Unigram tokenizer files. Training configuration is defined, but the Unigram training loop is not implemented yet.
- `numi-memory`: SQLite storage, CRUD, lexical ranking, embedding persistence, cosine similarity, and hybrid ranking.
- `src/model`: Transformer configuration, weight manifest, and generation-backend contract. Candle implementation follows after model configuration and weight format are fixed.
- `src/providers/huggingface`: repository identity and future Hub download/cache integration.
- `src/brain`: independent structured modules. They must not expose or imitate hidden chain-of-thought.
- `src/core`: conversation context and orchestration boundary.
- `src/api`: health and model metadata endpoints. Generation and SSE routes must not report success until a backend is loaded.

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

## Migration policy

The existing Python tokenizer and memory files remain temporarily as migration references. They are not runtime dependencies of the Rust workspace. Remove them only after Rust behavior and tests cover the required compatibility cases.

## Implementation order

1. Review the workspace, configuration, and initial crate tests on the target device.
2. Port tokenizer behavior and implement the Unigram training loop in Rust; add round-trip, determinism, Unicode, and serialization tests.
3. Complete memory migration and test persistence, lexical/vector ranking, deletion, and corruption handling.
4. Freeze the model configuration and tokenizer/weight manifest.
5. Implement Candle model loading and local inference.
6. Add Hugging Face downloads, cache, integrity checks, and offline local loading.
7. Connect planner, decision, guess, and self-review modules.
8. Add chat and SSE API routes backed by real inference.
9. Add resource benchmarks; keep vision disabled until separately designed.
