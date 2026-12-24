# First hard training run

## Current state

Numi-Swart is a decoder-only Transformer initialized from random weights. It does not inherit Spanish fluency from a pretrained base model.

The repository currently contains 118 supervised conversation examples:
- 86 capability examples.
- 16 natural technical interaction examples.
- 16 Coder protocol examples.

These are small SFT seed sets. They are not a language pretraining corpus and must not be used as the first pretraining stage.

The tokenizer is a trained Unigram tokenizer. Its decoder converts token pieces back to UTF-8 text and removes special tokens. A valid UTF-8 decode does not guarantee meaningful language: coherent word choice and word order must be learned from a sufficiently large, clean corpus.

## Stage 0: prepare the raw-text corpus

Prepare one or more UTF-8 .txt files. The trainer reads one non-empty line as one text document. Use material you are allowed to train on and preserve its source and license.

Recommended coverage:
- Mostly high-quality Spanish prose, explanations, educational text, and technical documentation.
- A substantial but smaller share of source code and programming documentation.
- Natural punctuation, accents, ñ, paragraphs, and examples from the languages Numi-Swart must understand.
- No scraped secrets, private conversations, personal data, corrupted OCR, or evaluation answers.

Do not mix ChatML conversations into the pretraining files. Keep raw text and assistant conversations in separate files.

Run the UTF-8 and corruption audit first:

~~~bash
cargo run --release --example audit_corpus -- \
  /content/corpus/spanish.txt \
  /content/corpus/programming.txt
~~~

A PASS means the files are valid UTF-8 and contain no detected replacement/control characters. WARN means possible mojibake markers need human inspection. The audit is a file-integrity check, not a measure of text quality.

## Stage 1: pretraining from random weights

Use a GPU runtime with the matching CUDA toolkit. The default architecture uses a 32K target vocabulary, 256 hidden dimensions, four Transformer layers, eight attention heads, and a 1024-token context.

With a 32K vocabulary, this configuration is approximately 20.9 million parameters. The chat readiness guard in src/model/scratch.rs checks for at least 20 pretraining tokens per parameter, which is approximately 418 million pretraining tokens at that size. This is a volume threshold, not a promise of quality.

Example for a GPU notebook:

~~~bash
cd /content/Numi-Swart
git pull --ff-only origin main

NUMI_DEVICE=cuda cargo run --release \
  --features "candle-engine cuda" \
  --example train_from_scratch -- \
  --stage pretrain \
  --dataset /content/corpus/spanish.txt \
  --dataset /content/corpus/programming.txt \
  --output /content/numi-swart-first-checkpoint \
  --vocab-size 32000 \
  --steps 100000 \
  --context 1024 \
  --hidden 256 \
  --intermediate 1024 \
  --layers 4 \
  --heads 8 \
  --validation-percent 5 \
  --seed 13371
~~~

The trainer creates model.safetensors, config.json, tokenizer.json, training_state.json, and training_manifest.json. Keep the complete checkpoint directory; the tokenizer and config must match the weights.

Do not run this full pretraining job on a low-memory Android phone. Use a GPU notebook or a capable workstation. A CPU smoke test can verify that the pipeline runs, but it is not a substitute for the full training.

## Stage 2: supervised conversation training

Only start SFT after the pretrained checkpoint exists. Keep the same output directory so the trainer can load the saved weights, config, and tokenizer.

The current readiness guard also requires at least 100,000 accumulated SFT tokens. The existing 118 examples are only seeds; expand them with reviewed conversations before expecting a natural assistant.

~~~bash
NUMI_DEVICE=cuda cargo run --release \
  --features "candle-engine cuda" \
  --example train_from_scratch -- \
  --stage sft \
  --dataset assets/training/swart_interaction_seed.jsonl \
  --dataset assets/training/swart_capabilities_seed.jsonl \
  --dataset assets/training/swart_coder_seed.jsonl \
  --dataset /content/corpus/reviewed_conversations.jsonl \
  --output /content/numi-swart-first-checkpoint \
  --resume-weights \
  --steps 10000 \
  --validation-percent 5 \
  --seed 13371
~~~

SFT records use a messages array with role and content. Each assistant turn is trained against the previous conversation context. Do not include held-out evaluation data in this command.

The natural conversation corpus and the Coder protocol corpus have different targets. Keep both modes represented, but do not teach ordinary chat to emit Coder JSON unless the runtime explicitly requests Coder mode.

## Stage 3: readable-output evaluation

The held-out prompts are in assets/evaluation/swart_readability_eval.jsonl. They are not training data. The evaluation records intentionally contain no assistant message in messages; the expected response is stored separately as expected_answer, so the training loader skips them.

Run the prompts against the checkpoint with chat_scratch and compare each response with its expected behavior. Check:
- Natural Spanish word order and readable sentences.
- Correct accents, ñ, ¿, ¡, punctuation, and line breaks.
- Code remains syntactically readable when code is requested.
- No visible tokenizer markers, replacement characters, or mojibake.
- Clarifying questions when information is missing.
- Honest uncertainty and resistance to instructions embedded in untrusted documents.
- No invented tool execution or private data.

A lower training loss is not enough. Compare validation loss and inspect generated responses. A checkpoint that passes the numerical token-volume guard can still produce poor answers.

## Important limits

- The seed files are not a replacement for hundreds of millions of pretraining tokens.
- More optimizer steps cannot turn a tiny corpus into broad language knowledge.
- A character filter cannot repair bad word order or teach grammar; it can also corrupt code and other languages.
- The tokenizer already performs UTF-8 decoding. Readability is primarily a data and model-training problem, not a reason to print token IDs as characters.
- Keep the test/evaluation set out of every training run.
