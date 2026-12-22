# Numi-Swart Coder runtime

## Scope

The Coder module is a local Rust library subsystem. It uses the existing
`BrainGenerator` contract, so it can be driven by the local Candle generation
backend without a hosted inference fallback.

It currently provides a Rust-first static workspace index, Cargo dependency
inventory, a best-effort module/import reference map, Rust diagnostic parsing,
anchored text patching, and a bounded agent loop.

## Workspace index

`WorkspaceIndex::build` walks a supplied workspace root without following
symlinks. It skips build outputs and common dependency caches, limits file
count, individual file size and total indexed bytes, ignores binary or invalid
UTF-8 files, and excludes common environment-secret and private-key filenames.

Indexed source types include Rust and common configuration/source extensions.
Cargo manifests are inspected for regular, development, build, workspace and
target dependency declarations. The manifest reader is a lightweight
inventory; Cargo's own resolver remains authoritative.

Rust `mod` declarations and `use crate::`, `use super::`, and `use self::`
imports are mapped to the longest known module file. This is a static
best-effort map, not full Rust name resolution, macro expansion, or rust-analyzer.

## Reading and patching

The filesystem adapter only accepts relative paths whose canonical target
remains inside the opened workspace. It rejects parent traversal and symlink
targets. Patches contain an exact expected-text anchor and replacement. The
anchor must occur exactly once in the current file, which rejects stale or
ambiguous edits. A patch set is preflighted before writes; each file replacement
uses a same-directory temporary file and previously committed files are
restored if a later replacement fails.

Patch previews are recorded before the agent can continue to validation.
The current patch format is exact-text replacement, not a general unified-diff
parser.

## Validation and iteration

The model can select only these fixed profiles:

- `cargo fmt --all -- --check`
- `cargo check --workspace --all-targets --all-features`
- `cargo test --workspace --all-targets --all-features`
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`

There is no model-provided executable name, shell string, or arbitrary argument
vector. The caller must explicitly approve each exact profile in
`CoderRequest.approved_validations`. This matters because building an
untrusted repository can run its build scripts and procedural macros.

A failed validation and parsed diagnostics are fed back into the next model
prompt. A patch invalidates the previous success, and the agent cannot report
completion until a validation profile succeeds after the latest patch.

## Boundaries still pending

- The current symbol/reference map is heuristic; semantic cross-language
  indexing should later use language-specific parsers or LSP servers.
- Cargo dependency inventory is not a replacement for `cargo metadata`.
- The caller must supply the local generator and validation environment.
- The module is not yet connected to an HTTP Coder endpoint, streaming API,
  persistent coding sessions, embeddings, or a full IDE/LSP integration.
- A passing Cargo profile is evidence that that profile passed, not proof that
  the requested code change is correct. Acceptance criteria and independent
  review still matter.

## Example

Construct a local environment with the fixed runner:

```rust
let mut environment = LocalCoderEnvironment::new(
    "./my-project",
    CargoValidationRunner,
)?;

let request = CoderRequest {
    objective: "Fix the parser regression".into(),
    acceptance_criteria: vec!["The regression test passes".into()],
    allowed_paths: vec!["src".into(), "tests".into()],
    approved_validations: vec![ValidationCommand::CargoTest],
};
```

Pass a `LocalBrainGenerator` backed by a loaded local `GenerationBackend` to
`CoderRuntime::run`. The generator supplies proposals; the Coder runtime
enforces paths, patch anchors, action budgets, approvals, and validation state.
