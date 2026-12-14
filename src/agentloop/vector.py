"""Long-term memory: a vector store interface and an in-memory implementation."""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from agentloop.tools import Tool, tool


@runtime_checkable
class Embedder(Protocol):
    """Turns texts into vectors. One vector per input text, all the same length."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text."""
        ...


class HashEmbedder:
    """Deterministic bag-of-words embedder for tests and offline demos.

    Each lowercase word is hashed into one of ``dim`` buckets, so texts that
    share words get a high cosine similarity. It is not semantic: use a real
    embedding model in production.
    """

    def __init__(self, dim: int = 64) -> None:
        if dim < 1:
            raise ValueError("dim must be at least 1")
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one bag-of-words vector per text."""
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            vec[int.from_bytes(digest[:4], "big") % self.dim] += 1.0
        return vec


@dataclass(frozen=True)
class MemoryRecord:
    """A stored text with its id and metadata."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchHit:
    """A record returned by a search, with its cosine similarity ``score``."""

    record: MemoryRecord
    score: float


@runtime_checkable
class VectorMemory(Protocol):
    """Long-term memory: store texts, then recall the most similar ones."""

    async def add(self, text: str, metadata: dict[str, Any] | None = None) -> str:
        """Store ``text`` and return the id of the new record."""
        ...

    async def search(
        self, query: str, k: int = 3, *, where: dict[str, Any] | None = None
    ) -> list[SearchHit]:
        """Return up to ``k`` records most similar to ``query``, best first."""
        ...

    async def delete(self, record_id: str) -> bool:
        """Remove a record. Returns whether it existed."""
        ...


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity; 0.0 if either vector is all zeros."""
    if len(a) != len(b):
        raise ValueError(f"vector size mismatch: {len(a)} != {len(b)}")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)


class InMemoryVectorMemory:
    """Brute-force cosine search over vectors held in a dict."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._items: dict[str, tuple[MemoryRecord, list[float]]] = {}

    def __len__(self) -> int:
        return len(self._items)

    async def add(self, text: str, metadata: dict[str, Any] | None = None) -> str:
        """Embed and store ``text``; returns the new record id."""
        (vector,) = await self.embedder.embed([text])
        record_id = uuid.uuid4().hex
        self._items[record_id] = (MemoryRecord(record_id, text, dict(metadata or {})), vector)
        return record_id

    async def search(
        self, query: str, k: int = 3, *, where: dict[str, Any] | None = None
    ) -> list[SearchHit]:
        """Return up to ``k`` hits, best first. ``where`` filters on exact metadata values."""
        if k < 1:
            return []
        (qvec,) = await self.embedder.embed([query])
        hits = [
            SearchHit(record, cosine(qvec, vector))
            for record, vector in self._items.values()
            if not where or all(record.metadata.get(key) == v for key, v in where.items())
        ]
        hits.sort(key=lambda h: h.score, reverse=True)  # stable: ties keep insertion order
        return hits[:k]

    async def delete(self, record_id: str) -> bool:
        """Remove a record. Returns whether it existed."""
        return self._items.pop(record_id, None) is not None


def memory_tools(memory: VectorMemory, *, k: int = 3) -> list[Tool]:
    """Expose ``remember`` and ``recall`` tools so an agent can use the memory."""

    @tool
    async def remember(text: str) -> str:
        """Store a fact in long-term memory.

        Args:
            text: The fact to remember.
        """
        await memory.add(text)
        return "stored"

    @tool
    async def recall(query: str) -> str:
        """Search long-term memory for facts related to a query.

        Args:
            query: What to look for.
        """
        hits = await memory.search(query, k)
        return "\n".join(f"- {h.record.text}" for h in hits) or "nothing found"

    return [remember, recall]
