"""Small persistent, local-first memory store with lexical relevance retrieval.

Memory is deliberately separate from model weights. It stores explicit text
records in SQLite and retrieves them using a transparent TF-IDF-style score.
No network, embedding service, or third-party package is required.
"""
from __future__ import annotations

import math
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


_WORD = re.compile(r"[\w]+", re.UNICODE)


def _terms(text: str) -> list[str]:
    return [term.casefold() for term in _WORD.findall(text)]


@dataclass(frozen=True)
class MemoryItem:
    id: int
    content: str
    category: str
    created_at: float
    updated_at: float
    score: float = 0.0


class MemoryStore:
    """SQLite-backed memory with explicit add, search, update and delete APIs."""

    def __init__(self, path: str | Path = "numi_memory.sqlite3") -> None:
        self.path = str(path)
        self._db = sqlite3.connect(self.path)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL CHECK(length(trim(content)) > 0),
                category TEXT NOT NULL DEFAULT 'general',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._db.execute(
            "CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category)"
        )
        self._db.commit()

    def add(self, content: str, category: str = "general") -> int:
        content = content.strip()
        category = category.strip() or "general"
        if not content:
            raise ValueError("Memory content cannot be empty")
        now = time.time()
        cursor = self._db.execute(
            "INSERT INTO memories(content, category, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (content, category, now, now),
        )
        self._db.commit()
        return int(cursor.lastrowid)

    def get(self, memory_id: int) -> MemoryItem | None:
        row = self._db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._to_item(row) if row else None

    def update(self, memory_id: int, content: str, category: str | None = None) -> bool:
        content = content.strip()
        if not content:
            raise ValueError("Memory content cannot be empty")
        now = time.time()
        if category is None:
            cursor = self._db.execute(
                "UPDATE memories SET content = ?, updated_at = ? WHERE id = ?",
                (content, now, memory_id),
            )
        else:
            cursor = self._db.execute(
                "UPDATE memories SET content = ?, category = ?, updated_at = ? WHERE id = ?",
                (content, category.strip() or "general", now, memory_id),
            )
        self._db.commit()
        return cursor.rowcount > 0

    def delete(self, memory_id: int) -> bool:
        cursor = self._db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._db.commit()
        return cursor.rowcount > 0

    def clear(self, category: str | None = None) -> int:
        if category is None:
            cursor = self._db.execute("DELETE FROM memories")
        else:
            cursor = self._db.execute("DELETE FROM memories WHERE category = ?", (category,))
        self._db.commit()
        return cursor.rowcount

    def list(self, category: str | None = None, limit: int = 100) -> list[MemoryItem]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if category is None:
            rows = self._db.execute(
                "SELECT * FROM memories ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = self._db.execute(
                "SELECT * FROM memories WHERE category = ? ORDER BY updated_at DESC LIMIT ?",
                (category, limit),
            ).fetchall()
        return [self._to_item(row) for row in rows]

    def search(self, query: str, limit: int = 5, category: str | None = None) -> list[MemoryItem]:
        """Return lexical TF-IDF-ranked matches; ties are stable by newest update."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        query_terms = set(_terms(query))
        if not query_terms:
            return []
        if category is None:
            rows = self._db.execute("SELECT * FROM memories").fetchall()
        else:
            rows = self._db.execute(
                "SELECT * FROM memories WHERE category = ?", (category,)
            ).fetchall()
        documents = [(row, _terms(row["content"])) for row in rows]
        documents = [(row, terms) for row, terms in documents if terms]
        if not documents:
            return []
        total = len(documents)
        document_frequency = {
            term: sum(1 for _, terms in documents if term in set(terms))
            for term in query_terms
        }
        ranked: list[MemoryItem] = []
        for row, terms in documents:
            counts = {term: terms.count(term) for term in query_terms}
            score = 0.0
            for term, count in counts.items():
                if count:
                    inverse_frequency = math.log(1 + total / (1 + document_frequency[term]))
                    score += (1 + math.log(count)) * inverse_frequency
            if score > 0:
                ranked.append(self._to_item(row, score))
        ranked.sort(key=lambda item: (-item.score, -item.updated_at, item.id))
        return ranked[:limit]

    @staticmethod
    def _to_item(row: sqlite3.Row, score: float = 0.0) -> MemoryItem:
        return MemoryItem(
            id=int(row["id"]),
            content=str(row["content"]),
            category=str(row["category"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            score=score,
        )

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
