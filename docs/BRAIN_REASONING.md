# Brain and Reasoning runtime

## What it is

`src/brain/runtime.rs` implements a bounded controller around a local
`GenerationBackend`. It does not replace the neural model, expose hidden
chain-of-thought, or prove that generated text is true. It asks the model for
structured decisions and applies deterministic provenance, scope, and resource
checks around those decisions.

## Runtime flow

```text
TaskContract
    |
    v
Context + Perception Evidence + SQLite Recall
    |
    v
LocalBrainGenerator -> structured BrainTurn
    |
    +--> hypotheses (must cite supporting evidence)
    +--> observations / predictions (EpistemicClaim)
    +--> unknowns
    +--> action alternatives (must cite evidence)
    |
    v
ReasoningEngine -> rank eligible alternatives
    |
    v
ToolExecutor -> authorization -> optional approval -> execution
    |
    +--> tool result/failure -> evidence ledger -> next cycle
    |
    v
CompletionVerifier -> accept OR return failure for correction
    |
    v
Verified lesson -> episodic memory
```

## Evidence and epistemic state

Every `Evidence` item has an ID, content, source, and kind. IDs are the only
valid way for model output to refer to evidence. The runtime distinguishes:

- **Evidence**: source-labelled input from a user, memory, a tool, or local
  perception. Evidence is not automatically proof of the claims it contains.
- **Hypothesis**: a possible explanation with a model-estimated confidence and
  at least one supporting evidence ID. Optional counter-evidence is retained.
- **Observation claim**: a statement about evidence, accepted only when it
  cites one or more known supporting IDs.
- **Prediction claim**: a forward-looking statement with supporting evidence
  and an explicit time/event horizon.
- **Unknown**: uncertainty preserved explicitly instead of being filled by an
  unsupported answer.

Confidence is an estimate, not a calibrated probability. The validator checks
IDs, required provenance, duplicate IDs, field sizes, and prediction horizons.
It cannot determine semantic entailment: a model can cite a relevant-looking
ID while misinterpreting its content. The independent verifier and evaluations
must check that separately.

## Structured model response

The model returns one JSON object. Optional arrays default to empty. A compact
example (the evidence ID must exist in the current state):

```json
{
  "intent_summary": "Diagnose the parser test failure",
  "subgoals": [
    "Inspect the failing test output",
    "Locate the parser code",
    "Apply a minimal fix",
    "Run the relevant tests"
  ],
  "hypotheses": [
    {
      "id": "h-parser",
      "statement": "The parser rejects a valid trailing delimiter",
      "confidence": 0.72,
      "evidence_for": ["tool-test-1"],
      "evidence_against": []
    }
  ],
  "unknowns": ["Whether the same behavior occurs for Unicode input"],
  "claims": [
    {
      "id": "observed-test",
      "statement": "The test output reports one parser assertion failure",
      "kind": "observation",
      "confidence": 1.0,
      "evidence_for": ["tool-test-1"],
      "evidence_against": [],
      "horizon": null
    },
    {
      "id": "predicted-test",
      "statement": "The parser regression test should pass after the delimiter fix",
      "kind": "prediction",
      "confidence": 0.65,
      "evidence_for": ["tool-test-1"],
      "evidence_against": [],
      "horizon": "after the next targeted test run"
    }
  ],
  "decision_summary": "Inspect the parser implementation before editing",
  "action": {
    "type": "call_tool",
    "name": "read_file",
    "arguments": {"path": "src/parser.rs"},
    "purpose": "Compare the parser behavior with the failing assertion"
  }
}
```

Alternative actions use the same action shape plus bounded scoring fields
(`expected_value`, `cost`, `risk`, `evidence_strength`) and an
`evidence_ids` array. Alternatives with missing or unknown evidence IDs are
excluded before ranking. The scores remain model estimates; they are not
independent measurements.

## Plan tracking

Each reasoning cycle produces either a plan from the selected action alternative
or a bounded plan from the model's subgoals. The selected plan is retained in
BrainRunReport.plan and included in the next model prompt, so tool results and
verifier failures are considered against the existing task decomposition.
Plan steps are proposed work, not proof of completion.

## Scope, correction, and verification

- `TaskContract` is immutable: objective, constraints, acceptance criteria,
  exclusions, and context are preserved across cycles.
- Only tools returned by `ToolExecutor::available_tools` can be requested.
  The executor must authorize scope and validate arguments again.
- `requires_confirmation` tools stop at an approval boundary; the runtime
  does not execute them.
- Tool observations and failures return to the evidence ledger for the next
  model turn.
- A final answer citing unknown evidence IDs is rejected. When any evidence is
  present, the final answer must cite at least one known ID.
- CompletionVerifier is injected; the runtime never marks an answer complete
  just because the task generator produced it.
- IndependentModelVerifier is a local verifier adapter that uses a separate
  BrainGenerator. Give it a different local checkpoint from the task generator
  to reduce correlated mistakes. Malformed output, token-budget overruns,
  unknown/duplicate references, and missing citations fail closed.
- A rejected answer and its reasons are supplied to the next reasoning cycle
  for correction. Verifier citations must refer to known evidence IDs.
- Only a verifier-accepted outcome can be saved as a verified lesson.

## Budgets

`ReasoningBudget` caps cycles, model calls, generated tokens per call and in
total, context tokens, tool calls, and evidence items. Model-turn text, action
arguments, hypotheses, claims, and tool observations also have size limits.

Before generation, Brain counts the serialized prompt with the configured
tokenizer. `LocalBrainGenerator` uses the actual Unigram tokenizer; other
generator adapters may override `BrainGenerator::count_tokens`. When the
prompt is too large, Brain rebuilds it through progressively smaller
projections of tools, evidence, hypotheses, claims, and verification failures.
It does not silently cut the task contract or send a prompt that still exceeds
the budget; it returns a blocked run with the measured count.

Prompt evidence is ranked by task-term overlap and recency, retaining up to four
initial context anchors so recent and relevant tool observations have room.
This avoids letting old context consume every evidence slot.

## Wiring

A caller supplies four parts:

1. A `LocalBrainGenerator` built from the Unigram tokenizer and a loaded local
   `GenerationBackend` (for example, `CandleLlamaEngine`).
2. A `ToolExecutor` implementation that lists tools and enforces permissions.
3. A `CompletionVerifier` implementation independent from the generator.
4. Optional MemoryStoreAdapter over numi-memory. Without query embeddings,
   recall is lexical; vector ranking activates only when a caller supplies
   compatible embeddings.
5. An IndependentModelVerifier built with a second local generator and its own
   context/output budgets. The adapter is implemented, but model weights are not
   silently downloaded or selected for verification.

The Brain runtime is currently a Rust library component. It is not yet wired to
an HTTP chat route, persistent API sessions, or SSE streaming. No model weights,
embedding generator, or unrestricted shell tool are silently created.
