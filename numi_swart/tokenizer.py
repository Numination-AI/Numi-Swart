"""Trainable byte-level BPE tokenizer implemented using only the Python standard library.

The base vocabulary is all 256 byte values. Learned merge tokens are assigned
IDs starting at 256, so every UTF-8 string remains representable without an
unknown-token fallback.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable


class ByteBPETokenizer:
    FORMAT_VERSION = 1
    BYTE_VOCAB_SIZE = 256

    def __init__(self, merges: Iterable[tuple[int, int]] = ()) -> None:
        self.merges: list[tuple[int, int]] = []
        self.ranks: dict[tuple[int, int], int] = {}
        self.token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for pair in merges:
            self._append_merge(int(pair[0]), int(pair[1]))

    @property
    def vocab_size(self) -> int:
        return self.BYTE_VOCAB_SIZE + len(self.merges)

    def _append_merge(self, left: int, right: int) -> int:
        pair = (left, right)
        if pair in self.ranks:
            raise ValueError(f"Duplicate BPE merge: {pair}")
        if left not in self.token_bytes or right not in self.token_bytes:
            raise ValueError(f"Merge references unknown token: {pair}")
        token_id = self.BYTE_VOCAB_SIZE + len(self.merges)
        self.merges.append(pair)
        self.ranks[pair] = len(self.merges) - 1
        self.token_bytes[token_id] = self.token_bytes[left] + self.token_bytes[right]
        return token_id

    @staticmethod
    def _best_pair(tokens: list[int], ranks: dict[tuple[int, int], int]) -> tuple[int, int] | None:
        candidates = ((ranks[(a, b)], (a, b)) for a, b in zip(tokens, tokens[1:]) if (a, b) in ranks)
        best = min(candidates, default=None)
        return best[1] if best is not None else None

    def _encode_bytes(self, data: bytes) -> list[int]:
        tokens = list(data)
        while len(tokens) > 1:
            pair = self._best_pair(tokens, self.ranks)
            if pair is None:
                break
            merged_id = self.BYTE_VOCAB_SIZE + self.ranks[pair]
            merged: list[int] = []
            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pair:
                    merged.append(merged_id)
                    i += 2
                else:
                    merged.append(tokens[i])
                    i += 1
            tokens = merged
        return tokens

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("encode expects a string")
        return self._encode_bytes(text.encode("utf-8"))

    def decode_bytes(self, token_ids: Iterable[int]) -> bytes:
        output = bytearray()
        for token_id in token_ids:
            if token_id not in self.token_bytes:
                raise ValueError(f"Unknown token ID: {token_id}")
            output.extend(self.token_bytes[token_id])
        return bytes(output)

    def decode(self, token_ids: Iterable[int]) -> str:
        return self.decode_bytes(token_ids).decode("utf-8", errors="replace")

    def train(self, texts: Iterable[str], vocab_size: int, min_frequency: int = 2) -> "ByteBPETokenizer":
        """Learn deterministic BPE merges from an iterable of training strings.

        Training mutates this tokenizer and starts from the byte vocabulary.
        The input should be a representative, licensed training corpus.
        """
        if vocab_size < self.BYTE_VOCAB_SIZE:
            raise ValueError("vocab_size must be at least 256")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2")
        corpus = [list(text.encode("utf-8")) for text in texts]
        self.merges.clear()
        self.ranks.clear()
        self.token_bytes = {i: bytes([i]) for i in range(256)}

        target_merges = vocab_size - self.BYTE_VOCAB_SIZE
        for _ in range(target_merges):
            counts: Counter[tuple[int, int]] = Counter()
            for sequence in corpus:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            # Stable tie-break: highest frequency, then lowest token IDs.
            pair, frequency = min(counts.items(), key=lambda item: (-item[1], item[0]))
            if frequency < min_frequency:
                break
            new_id = self._append_merge(*pair)
            updated: list[list[int]] = []
            for sequence in corpus:
                merged: list[int] = []
                i = 0
                while i < len(sequence):
                    if i + 1 < len(sequence) and (sequence[i], sequence[i + 1]) == pair:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(sequence[i])
                        i += 1
                updated.append(merged)
            corpus = updated
        return self

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "type": "byte-level-bpe",
            "vocab_size": self.vocab_size,
            "merges": self.merges,
        }
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != cls.FORMAT_VERSION or payload.get("type") != "byte-level-bpe":
            raise ValueError("Unsupported tokenizer file format")
        tokenizer = cls(tuple(pair) for pair in payload["merges"])
        if payload.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match its merge table")
        return tokenizer
