"""Embed project chunks and questions with a LangChain model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings
    from chunking import Chunk


@dataclass(frozen=True)
class EmbeddedChunk:
    chunk: Chunk
    vector: list[float]


def embed_chunks(
    chunks: Sequence[Chunk], model: Embeddings
) -> list[EmbeddedChunk]:
    """Return one vector per chunk, in input order."""
    all_embedding_text = [chunk.embedding_text for chunk in chunks]
    embed_documents = model.embed_documents(all_embedding_text)
    chunks_and_embed = []
    for chunk, vector in zip(chunks, embed_documents, strict=True):
        chunks_and_embed.append(EmbeddedChunk(chunk, vector))

    return chunks_and_embed


def embed_question(question: str, model: Embeddings) -> list[float]:
    """Return a question vector in the same space as the indexed chunks."""
    return model.embed_query(question)
