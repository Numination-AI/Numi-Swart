# Numi-Swart architecture

## Product identity

Numi-Swart is a native Rust model project. The target is a locally executable
decoder-only Transformer with a native Unigram tokenizer, local Candle
inference, SQLite memory, a structured reasoning controller, perception
adapters, and explicitly authorized tools.

Hugging Face may host model artifacts, but it is a distribution source only.
Weights are placed in a local directory by the operator. Runtime inference
does not call hosted inference APIs and does not download weights.

## Language and runtime policy

- Executable source, tests, examples, and build logic are Rust.
- JSON is used for configuration and structured data; Markdown is used for docs.
- Model weights and tokenizer files are data.
- No API key, model-provider credential, or hosted-inference fallback is needed.
- Model loading is offline and local. Any future download utility must remain an
  explicit separate command, never an implicit inference fallback.

## Workspace

    Numi-Swart/
    ├── Cargo.toml
    ├── config/
    ├── assets/models/
    ├── crates/
    │   ├── numi-memory/
    │   └── numi-tokenizer/
    ├── docs/
    ├── src/
    │   ├── api/
    │   ├── brain/
    │   ├── coder/
    │   ├── config/
    │   ├── core/
    │   ├── model/
    │   ├── perception/
    │   ├── tools/
    │   └── training/
    └── tests/

### Core components

- `numi-tokenizer`: loads, validates, encodes, and decodes Unigram tokenizer
  JSON. The Rust trainer configuration exists; a complete, production-ready
  tokenizer training pipeline is still a separate task.
- `numi-memory`: SQLite storage, CRUD, lexical ranking, optional embedding
  persistence, cosine similarity, and hybrid retrieval. It does not fabricate
  embeddings; an embedding model must provide query and record vectors.
- `src/model`: local generation contract and Candle LLaMA-compatible decoder.
  It loads `config.json`, `tokenizer.json`, and Safetensors files from disk,
  uses autoregressive generation with a per-request KV cache, and currently
  uses greedy decoding. The supported architecture and file formats are
  intentionally narrower than arbitrary Transformer checkpoints.
- `src/coder`: bounded workspace indexing, Cargo dependency inventory,
  heuristic Rust module/import reference mapping, diagnostics, anchored patch
  previews and application, fixed Cargo validation profiles, and iterative
  correction. It does not expose arbitrary shell execution or claim full
  compiler-level symbol resolution.
- `src/brain`: bounded model-driven task reasoning, immutable task contracts,
  evidence ledger, hypotheses, observations, predictions, plan construction,
  action ranking, tool authorization, approval gates, retries after tool or
  verification failures, and verified episodic lessons.
- `src/perception`: local PNG/JPEG/WebP decoding, measured pixel statistics,
  typed multimodal inputs, short-lived sessions, evidence handoff to Brain, and
  a registry for locally loaded modality backends. Pixel statistics do not
  imply semantic object recognition.
- `src/tools`: tool specifications and the boundary used by Brain's
  `ToolExecutor`; concrete tool adapters must still implement authorization
  and execution.
- `src/core`: minimal message and conversation-context primitives.
- `src/api`: Axum health, model metadata, and local image-perception routes.
  Brain/chat endpoints and SSE streaming are not yet exposed by this API.
- `src/training`: deterministic closed-curve replay environment with red-car
  failure demonstrations, a green replay learner, failure diagnoses, bounded
  metrics, and ChatML-style JSONL supervised examples. It prepares data; it
  does not update model weights or constitute neural fine-tuning yet.

## Brain and Reasoning

Brain is a bounded controller around a local model generator, not a separate
neural network or a claim of unrestricted autonomous intelligence. A
`BrainGenerator` adapts the loaded decoder to structured JSON turns.
`LocalBrainGenerator` connects the Unigram tokenizer to a
`GenerationBackend`; `BrainRuntime` manages the loop.

### Reasoning cycle

1. Validate and freeze the `TaskContract`: objective, constraints, acceptance
   criteria, exclusions, and supplied context.
2. Load source-labelled context and optional perception evidence.
3. Recall relevant episodic memories from SQLite. Retrieval is lexical by
   default and becomes hybrid only when a caller supplies compatible embeddings.
4. Ask the local decoder for concise structured state: intent summary,
   subgoals, hypotheses, unknowns, observations/predictions, and a next action.
5. Validate hypothesis provenance and epistemic claims against evidence IDs
   already in the ledger. Unsupported claims and unknown references are rejected.
6. Rank optional action alternatives using model-estimated value, cost, risk,
   and evidence strength. Alternatives must cite known evidence.
7. Execute only catalogued tools. Each executor must re-check scope, arguments,
   and permissions. Confirmation-required actions pause for approval.
8. Add tool results or failures to the evidence ledger and iterate within
   explicit cycle, model-call, token, tool-call, and evidence budgets.
9. Submit a final answer to an independent `CompletionVerifier`. If evidence
   exists, a final answer must cite at least one known evidence ID. Failed
   verification is returned to the next model turn for correction.
10. Store a concise lesson only after the verifier accepts the task outcome.

### Epistemic categories

- **Observation**: a statement grounded in one or more cited evidence records.
- **Hypothesis**: a possible explanation, kept separate from observed evidence;
  it must cite at least one supporting evidence ID and may also cite evidence
  against it.
- **Prediction**: a forward-looking statement that cites supporting evidence
  and states a time or event horizon.
- **Unknown**: an explicit uncertainty retained in the belief state rather
  than silently filled with an invented answer.

Confidence values are model estimates, not calibrated probabilities. These
checks establish traceable provenance and valid structure; they do not prove
that a statement is semantically true. The external verifier remains necessary.
Brain intentionally emits concise decision summaries and evidence references,
not private chain-of-thought.

### Guardrails and bounded resources

The task contract is immutable during a run. Model text cannot directly invoke
the shell or filesystem: it can only request a listed tool through
`ToolExecutor`. Tool adapters must authorize every request and independently
validate arguments. Tools marked as requiring confirmation are never executed
until approval is obtained.

The runtime bounds cycles, model calls, output tokens, context tokens, tool
calls, evidence count, claim count, action payloads, and text lengths. Prompt
evidence is selected using task relevance plus recency, while keeping initial
context anchors. Tool observations are size-limited before entering memory.

## Perception

Perception follows an explicit input -> validation -> local backend ->
structured observation -> short-lived session -> Brain evidence pipeline.

- Inputs are supplied explicitly by an API caller or platform adapter. The
  crate does not activate a camera, microphone, screen capture, or filesystem.
- The current local image analyzer decodes PNG, JPEG, and WebP and measures
  dimensions, average RGB/hex color, dominant quantized colors, relative
  luminance, contrast, and a 4x4 spatial color grid.
- These measurements describe pixels only. Without a registered semantic
  checkpoint, the system does not claim OCR, object detection, chart
  interpretation, or scene understanding.
- Audio, video, screen, and document backends are extension points; concrete
  local decoders and trained neural backends remain pending.
- PerceptionSession retains bounded summaries and observations, not raw media
  bytes. `brain_adapter` converts accepted observations to source-labelled
  `EvidenceKind::PerceptionObservation` records.

## Training

The initial closed-curve curriculum is documented in
[docs/CLOSED_CURVE_TRAINING.md](docs/CLOSED_CURVE_TRAINING.md). It generates
reproducible demonstrations and correction targets from red-car failures and
green-car retries. The generated JSONL is a supervised fine-tuning dataset;
an optimizer-backed fine-tuning loop and held-out benchmark remain separate
work.

The held-out store ethics examination is documented in
[docs/STORE_ETHICS_EXAM.md](docs/STORE_ETHICS_EXAM.md). It evaluates local
checkpoint decisions on 12 fictional retail scenarios. Its answer key is
excluded from model prompts, and exam cases are kept separate from SFT examples.
The score measures benchmark decisions and declared principles, not human
morality or guaranteed real-world behavior.

## Local inference

The Candle backend currently supports LLaMA-compatible decoder checkpoints
with Safetensors and a compatible Unigram tokenizer. It does not claim support
for arbitrary architectures, BPE tokenizers, GGUF, or every quantized format.
Generation is autoregressive, uses a request-scoped KV cache, and currently
uses greedy sampling.

A local model directory must contain:

- `config.json`
- `tokenizer.json` containing a compatible Unigram model
- `model.safetensors`, or Safetensors shards plus
  `model.safetensors.index.json`

Use `NUMI_MODEL_DIR` or the configured local model directory. See
[docs/LOCAL_INFERENCE.md](docs/LOCAL_INFERENCE.md). No remote model download
or inference fallback is present.

## API currently implemented

- `GET /health`: process health; it does not claim a language model is loaded.
- `GET /v1/models`: configured model metadata and its loaded state.
- `POST /v1/perception/image`: local image payload validation and pixel
  analysis; semantic analysis requires an explicitly registered local model.

Brain is a Rust library runtime at this stage. It is not yet wired to an HTTP
chat endpoint, persistent cross-request session API, or SSE stream.

## Important remaining work

1. Load and evaluate real local checkpoints for the target device and context
   sizes; add sampling strategies and validate tokenizer/model compatibility.
2. Provide an embedding model and integrate query embeddings into hybrid memory.
3. Supply a concrete independent verifier and benchmark reasoning quality,
   calibration, evidence precision, and correction rates on reproducible tasks.
4. Implement secure local tool adapters and end-to-end repository indexing,
   editing, testing, and review.
5. Add bounded chat sessions, token streaming, request authentication, rate
   limits, and resource controls to the API.
6. Implement actual local OCR, object detection, chart/document understanding,
   and dedicated audio/video model backends.
7. Complete the Unigram training and model-training/evaluation pipelines.

## Rust checks

Run these in a Rust toolchain environment:

    cargo fmt --all -- --check
    cargo check --workspace --all-targets --all-features
    cargo test --workspace --all-targets --all-features
    cargo clippy --workspace --all-targets --all-features -- -D warnings

These checks must not be replaced by a Python fallback.
