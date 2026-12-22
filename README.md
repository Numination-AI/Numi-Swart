---
license: apache-2.0
tags:
- numi-swart
- tokenizer
- byte-level-bpe
- memory
- from-scratch
---

# Numi-Swart

Numi-Swart is being built from first principles for the Numination ecosystem. The project starts with two foundations: a trainable tokenizer and persistent memory.

**Status:** foundational implementation. No language-model weights are included or claimed.

## 1. Byte-level BPE tokenizer

`ByteBPETokenizer` starts with all 256 byte values and learns merge rules from a supplied text corpus. It can represent every UTF-8 string without an unknown-token ID.

```python
from numi_swart import ByteBPETokenizer

tokenizer = ByteBPETokenizer()
tokenizer.train(["def add(a, b): return a + b"] * 100, vocab_size=512)
ids = tokenizer.encode("def add(a, b):")
print(ids)
print(tokenizer.decode(ids))
tokenizer.save("tokenizer.json")
```

Tokenizer files are JSON and contain the ordered merge table. Train only on data you have permission to use.

## 2. Persistent memory

`MemoryStore` stores explicit memory records in a local SQLite database. It supports add, get, update, delete, list, category filtering and lexical relevance search. It has no network dependency and does not silently collect information.

```python
from numi_swart import MemoryStore

with MemoryStore("numi_memory.sqlite3") as memory:
    memory_id = memory.add("Numination uses Supabase for its Edge API", "architecture")
    matches = memory.search("Where does the Edge API run?")
    for item in matches:
        print(item.id, item.category, item.content, item.score)
```

This first memory layer is transparent lexical retrieval, not semantic vector search. A later layer can add embeddings, consolidation, expiration and explicit memory policies without coupling those concerns to the tokenizer.

## Install and test

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check .
```

The core runtime uses only the Python standard library. Pytest and Ruff are development dependencies.

## Project principles

- Implement core components ourselves; do not wrap a pretrained tokenizer or model.
- Keep memory local-first and explicit.
- Keep training-data provenance separate from code licensing.
- Add complexity only when the foundation has tests and measurable requirements.

## License

Apache License 2.0. This license applies to the repository's code and documentation, not to external datasets or content later used for training.
