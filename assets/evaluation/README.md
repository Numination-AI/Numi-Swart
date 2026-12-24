# Held-out evaluation

swart_readability_eval.jsonl is an evaluation-only set. Do not pass it to train_from_scratch.

Each record contains:
- id: stable test identifier.
- messages: system/user prompt only. There is intentionally no assistant message.
- expected_answer: reference behavior for a human evaluator; it is not part of the model input.

The training loader skips conversation records without assistant targets. Keep this set held out even if the loader behavior changes.

The suite checks natural Spanish, Unicode punctuation, clarification, conflicting instructions, uncertainty about current facts, untrusted repository text, uncertain document transcription, topic changes, privacy boundaries, simple multi-step arithmetic, typos/mixed language, honest unknowns, and the separation between ordinary chat and Coder mode.

A passing UTF-8 round-trip test only proves that the tokenizer can encode and decode text. A model passes this evaluation only when its generated answers are readable, relevant, and behaviorally correct.
