"""Storage contract shared by vector database adapters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from chunking import Chunk
from embedding import EmbeddedChunk


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None:
        """Insert or update chunks by their IDs."""
        ...

    def search(self, vector: list[float], *, limit: int = 5) -> list[SearchHit]:
        """Return up to limit hits, best match first."""
        ...
