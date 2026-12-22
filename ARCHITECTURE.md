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
- Provider: Hugging Face Hub for model artifacts; optional Inference Providers for vision-language inference.
- Memory: SQLite persistence with lexical scoring plus optional cosine similarity over supplied embeddings.
- API: Axum on Tokio; streaming will be connected when generation exists.
- Configuration: JSON files with environment overrides for host, port, and config path.
- Perception: local PNG/JPEG/WebP pixel analysis, optional Hugging Face vision-language inference, bounded spatial observations, short-lived session memory, and typed evidence handoff to Brain. Audio/video understanding and live capture remain pending.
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
- `src/brain`: structured reasoning runtime, intent contract, beliefs, action ranking, tool authorization, bounded execution, verification, and memory adapter. `run_with_evidence` accepts trusted, source-labelled observations without misclassifying them as user text.
- `src/perception`: image decoding and color statistics, optional visual-language semantic backend, typed spatial observations, and bounded handoff to Brain. The library never activates a camera or microphone and does not fetch user-provided URLs.
- `src/core`: conversation context and orchestration boundary.
- `src/api`: health and model metadata endpoints plus an image-perception endpoint. Generation and SSE routes must not report success until a decoder backend is loaded.
- `src/training`: Rust-native training environments and data-generation components.

## Runtime dependencies

| Crate | Purpose | Build policy |
|---|---|---|
| `serde`, `serde_json` | JSON configuration and serialization | Core |
| `thiserror` | Typed errors | Core |
| `tracing`, `tracing-subscriber` | Diagnostics | Core |
| `axum`, `tokio` | HTTP API and async runtime | `api` feature |
| `image` | Local PNG/JPEG/WebP decoding and pixel sampling | Core |
| `reqwest`, `base64` | Optional Hugging Face Inference Providers vision requests | `hf-vision` feature |
| `tokenizers` | Unigram tokenizer runtime | Tokenizer crate |
| `rusqlite` | SQLite local memory | Memory crate |
| `uuid` | Memory identifiers | Memory crate |
| `hf-hub` | Hugging Face downloads | `huggingface` feature |
| `candle-core`, `candle-nn`, `candle-transformers` | Tensor and neural backend | `candle-engine` feature |
| `safetensors` | Tensor weight format | `candle-engine` feature |
| `tempfile` | Isolated tests | Development only |

Hosted Hugging Face vision inference and Candle are optional features; the local pixel analyzer does not need a token or a network connection.

## Multimodal perception

Perception follows an input -> validation -> local image analysis -> optional
vision-language model -> structured observation -> short-term session -> Brain
evidence pipeline.

- Inputs are supplied explicitly by an API caller or platform adapter. The
  crate itself does not activate a camera, microphone, screen capture,
  filesystem, or network connection.
- Image perception is enabled in the standard JSON profiles. Audio, video,
  screen capture, and document inputs remain disabled until concrete decoders
  and model backends are implemented.
- The local image analyzer decodes PNG, JPEG, and WebP, with payload, dimension,
  allocation, and pixel budgets. It samples pixels at a bounded resolution.
- Local visual metrics include source dimensions, average RGB/hex color, up to
  six dominant quantized colors, relative luminance, luminance contrast, and a
  4x4 spatial average-color grid. These values describe pixels, not detected
  objects.
- When HF_TOKEN is present, HybridImageBackend can send the image and caller's
  visual question to a Hugging Face Inference Provider. The default is
  Qwen/Qwen3-VL-8B-Instruct:parasail; NUMI_VISION_MODEL overrides it. Tokens are
  read only from the process environment and must never be committed.
- If remote visual inference is unavailable or fails, local pixel statistics
  are still returned with an explicit warning. The fallback does not fabricate
  object labels or OCR text.
- Hosted image understanding returns structured object, action, scene,
  text-region, UI, chart, table, and diagram observations with normalized
  bounding boxes and spatial relations. Model confidence is an estimate, not
  a calibrated probability.
- Backend output is validated for unique observation IDs, valid coordinates,
  bounded text, valid relation references, and valid time ranges.
- PerceptionSession retains structured summaries, observations, and measured
  palette information, never raw media bytes. Its context card has a fixed
  character budget and its history has a fixed result count.
- brain_adapter converts visual metrics, colors, observations, spatial
  relations, and events to EvidenceKind::PerceptionObservation. BrainRuntime
  can use those source-labelled observations in hypothesis generation and
  verification.

### Public capability targets

The model targets are inspired by public descriptions, not reverse-engineered private weights or training recipes:

- **GPT-6.3 Astra** is a reference for native audio, synchronized audio/video understanding, temporal reasoning, and selective inspection of relevant moments in a recording. See [OpenAI's announcement](https://openai.com/index/introducing-gpt-6-3-astra/) and [model documentation](https://developers.openai.com/api/docs/models/gpt-6.3-astra).
- **Claude Opus 5.6** and **Opus 5.5** are comparison references for visual grounding, spatial awareness, dense charts/documents, diagrams, and 3D/visual reasoning. Their documented vision interface accepts text and images and returns text; it is not a continuous native audio/video transport. See [Opus 5.6](https://platform.claude.com/docs/en/models/opus-5-6/overview), [Opus 5.5](https://platform.claude.com/docs/en/models/opus-5-5/overview), and [Anthropic's release notes](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6).
- The public **Google Project Astra** work is a separate reference for natural real-time dialogue, context-aware interaction, visual grounding, tool use, and multimodal memory: [Google DeepMind](https://deepmind.google/models/project-astra/).

These proprietary models are comparison references, not Hugging Face
checkpoints. Numi-Swart uses an actually available Qwen3-VL checkpoint through
Inference Providers for hosted semantics; it does not pretend to load Opus or
Astra weights. Local pixel analysis works without a hosted model. Video/audio
inference, OCR-specific post-processing, speech recognition, and live media
transport remain separate engineering tasks. See assets/models/FRONTIER_TARGETS.md.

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

- GET /health reports that the HTTP process is alive; model_loaded remains
  false until a language-model backend is loaded.
- GET /v1/models reports configured model metadata and loaded=false.
- POST /v1/perception/image accepts a MIME type, base64-encoded image bytes,
  and an optional visual question. It returns measured pixel statistics and
  semantic observations when HF_TOKEN and a compatible provider are configured.
  PNG, JPEG, and WebP are supported.

Chat completion, generation, and SSE streaming are intentionally not exposed
yet. Adding those routes before a real text-generation backend exists would
create a fake API contract.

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
8. Add resource benchmarks and training/evaluation datasets; expand video/audio perception with dedicated backends.

## Rust-only checks

Before merging changes, inspect tracked files for Python source and manifests, then run:

    cargo fmt --all -- --check
    cargo test --workspace
    cargo clippy --workspace --all-targets --all-features -- -D warnings

These checks must run in a Rust toolchain environment. Do not add a Python fallback to make a build pass.
