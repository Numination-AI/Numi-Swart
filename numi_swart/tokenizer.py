"""Deterministic byte-level BPE tokenizer for code and multilingual text.

The implementation is dependency-free. It uses reversible UTF-8 byte fallback,
a code-aware pre-tokenizer, deterministic merge training, and a heap-based
encoder. It is a research implementation, not a high-throughput Rust runtime.
"""
from __future__ import annotations

import heapq
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


_PRETOKEN_RE = re.compile(r"\s+|[^\W\d_]+|[0-9]+|_+|[^\w\s]", re.UNICODE)


def _split_camel_case(piece: str) -> list[str]:
    """Split Latin-style camelCase and acronym boundaries without losing text."""
    if len(piece) < 2 or not piece.isalpha():
        return [piece]
    cuts = [0]
    for i in range(1, len(piece)):
        prev, cur = piece[i - 1], piece[i]
        next_char = piece[i + 1] if i + 1 < len(piece) else ""
        if (prev.islower() and cur.isupper()) or (
            prev.isupper() and cur.isupper() and next_char and next_char.islower()
        ):
            cuts.append(i)
    cuts.append(len(piece))
    return [piece[a:b] for a, b in zip(cuts, cuts[1:])]


def pre_tokenize(text: str) -> list[str]:
    """Split text into whitespace, word, number, underscore and punctuation pieces.

    CamelCase/acronym boundaries are split inside alphabetic pieces. Joining the
    result always reconstructs the exact original string.
    """
    pieces: list[str] = []
    for match in _PRETOKEN_RE.finditer(text):
        piece = match.group(0)
        if piece.isalpha():
            pieces.extend(_split_camel_case(piece))
        else:
            pieces.append(piece)
    return pieces


class ByteBPETokenizer:
    FORMAT_VERSION = 2
    BYTE_VOCAB_SIZE = 256

    def __init__(
        self,
        merges: Iterable[tuple[int, int]] = (),
        special_tokens: Iterable[str] = (),
    ) -> None:
        self.merges: list[tuple[int, int]] = []
        self.ranks: dict[tuple[int, int], int] = {}
        self.token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        for pair in merges:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Each merge must contain exactly two token IDs")
            left, right = pair
            if isinstance(left, bool) or isinstance(right, bool):
                raise ValueError("Merge token IDs must be integers")
            self._append_merge(int(left), int(right))
        for token in special_tokens:
            if not isinstance(token, str) or not token:
                raise ValueError("Special tokens must be non-empty strings")
            if token in self.special_tokens:
                raise ValueError(f"Duplicate special token: {token!r}")
            token_id = self.BYTE_VOCAB_SIZE + len(self.merges) + len(self.special_tokens)
            self.special_tokens[token] = token_id
            self.token_bytes[token_id] = token.encode("utf-8")

    @property
    def vocab_size(self) -> int:
        return self.BYTE_VOCAB_SIZE + len(self.merges) + len(self.special_tokens)

    def _append_merge(self, left: int, right: int) -> int:
        pair = (left, right)
        if pair in self.ranks:
            raise ValueError(f"Duplicate BPE merge: {pair}")
        if left not in self.token_bytes or right not in self.token_bytes:
            raise ValueError(f"Merge references unknown or forward token: {pair}")
        token_id = self.BYTE_VOCAB_SIZE + len(self.merges)
        self.merges.append(pair)
        self.ranks[pair] = len(self.merges) - 1
        self.token_bytes[token_id] = self.token_bytes[left] + self.token_bytes[right]
        return token_id

    def _encode_piece(self, data: bytes) -> list[int]:
        if not data:
            return []
        tokens = list(data)
        size = len(tokens)
        previous = [i - 1 for i in range(size)]
        following = [i + 1 if i + 1 < size else -1 for i in range(size)]
        alive = [True] * size
        versions = [0] * size
        heap: list[tuple[int, int, int, int, int]] = []

        def push(left_index: int) -> None:
            if left_index < 0 or not alive[left_index]:
                return
            right_index = following[left_index]
            if right_index < 0 or not alive[right_index]:
                return
            rank = self.ranks.get((tokens[left_index], tokens[right_index]))
            if rank is not None:
                heapq.heappush(
                    heap,
                    (rank, left_index, right_index,
                     versions[left_index], versions[right_index]),
                )

        for i in range(size - 1):
            push(i)

        while heap:
            rank, left, right, left_version, right_version = heapq.heappop(heap)
            if (
                not alive[left]
                or not alive[right]
                or following[left] != right
                or versions[left] != left_version
                or versions[right] != right_version
                or self.ranks.get((tokens[left], tokens[right])) != rank
            ):
                continue

            tokens[left] = self.BYTE_VOCAB_SIZE + rank
            versions[left] += 1
            alive[right] = False
            versions[right] += 1
            after = following[right]
            following[left] = after
            if after >= 0:
                previous[after] = left
            push(previous[left])
            push(left)

        result: list[int] = []
        index = 0
        while index >= 0:
            if alive[index]:
                result.append(tokens[index])
            index = following[index]
        return result

    def _encode_plain(self, text: str) -> list[int]:
        result: list[int] = []
        for piece in pre_tokenize(text):
            result.extend(self._encode_piece(piece.encode("utf-8")))
        return result

    def encode(
        self,
        text: str,
        *,
        allowed_special: Iterable[str] = (),
    ) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("encode expects a string")
        allowed = set(allowed_special)
        unknown = allowed.difference(self.special_tokens)
        if unknown:
            raise ValueError(f"Unknown allowed special tokens: {sorted(unknown)!r}")

        if not self.special_tokens:
            return self._encode_plain(text)

        special_pattern = re.compile(
            "|".join(re.escape(token) for token in sorted(self.special_tokens, key=len, reverse=True))
        )
        result: list[int] = []
        cursor = 0
        for match in special_pattern.finditer(text):
            result.extend(self._encode_plain(text[cursor:match.start()]))
            special = match.group(0)
            if special not in allowed:
                raise ValueError(f"Disallowed special token in input: {special!r}")
            result.append(self.special_tokens[special])
            cursor = match.end()
        result.extend(self._encode_plain(text[cursor:]))
        return result

    def decode_bytes(self, token_ids: Iterable[int]) -> bytes:
        output = bytearray()
        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("Token IDs must be integers")
            if token_id not in self.token_bytes:
                raise ValueError(f"Unknown token ID: {token_id}")
            output.extend(self.token_bytes[token_id])
        return bytes(output)

    def decode(self, token_ids: Iterable[int], errors: str = "strict") -> str:
        return self.decode_bytes(token_ids).decode("utf-8", errors=errors)

    def train(
        self,
        texts: Iterable[str],
        vocab_size: int,
        min_frequency: int = 2,
    ) -> "ByteBPETokenizer":
        """Train deterministic merges over pre-tokenized corpus pieces."""
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise TypeError("vocab_size must be an integer")
        if vocab_size < self.BYTE_VOCAB_SIZE:
            raise ValueError("vocab_size must be at least 256")
        if isinstance(min_frequency, bool) or not isinstance(min_frequency, int):
            raise TypeError("min_frequency must be an integer")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2")

        corpus: list[list[int]] = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("Training corpus must contain only strings")
            corpus.extend(
                [list(piece.encode("utf-8")) for piece in pre_tokenize(text) if piece]
            )

        self.merges.clear()
        self.ranks.clear()
        self.token_bytes = {i: bytes([i]) for i in range(256)}
        # Special-token IDs follow learned merges; preserve their names.
        special_names = list(self.special_tokens)
        self.special_tokens.clear()

        target_merges = vocab_size - self.BYTE_VOCAB_SIZE
        for _ in range(target_merges):
            counts: Counter[tuple[int, int]] = Counter()
            for sequence in corpus:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            pair, frequency = min(counts.items(), key=lambda item: (-item[1], item[0]))
            if frequency < min_frequency:
                break

            new_id = self._append_merge(*pair)
            updated: list[list[int]] = []
            for sequence in corpus:
                merged: list[int] = []
                i = 0
                while i < len(sequence):
                    if (
                        i + 1 < len(sequence)
                        and (sequence[i], sequence[i + 1]) == pair
                    ):
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(sequence[i])
                        i += 1
                updated.append(merged)
            corpus = updated

        for token in special_names:
            token_id = self.BYTE_VOCAB_SIZE + len(self.merges) + len(self.special_tokens)
            self.special_tokens[token] = token_id
            self.token_bytes[token_id] = token.encode("utf-8")
        return self

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.FORMAT_VERSION,
            "type": "byte-level-bpe",
            "vocab_size": self.vocab_size,
            "merges": self.merges,
            "special_tokens": list(self.special_tokens),
            "pre_tokenizer": "numi-code-v1",
        }
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read tokenizer file: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("Tokenizer file must contain a JSON object")
        version = payload.get("format_version")
        if version not in (1, cls.FORMAT_VERSION):
            raise ValueError("Unsupported tokenizer file format")
        if payload.get("type") != "byte-level-bpe":
            raise ValueError("Unsupported tokenizer type")
        merges = payload.get("merges")
        if not isinstance(merges, list):
            raise ValueError("Tokenizer merges must be a list")
        special_tokens = payload.get("special_tokens", [])
        if not isinstance(special_tokens, list):
            raise ValueError("special_tokens must be a list")
        tokenizer = cls(merges, special_tokens)
        if payload.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match its merge table")
        return tokenizer
