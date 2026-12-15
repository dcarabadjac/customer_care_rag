"""Prepare chunk and query embeddings."""

from .config import EmbeddingConfig
from .embedder import EmbeddedChunk, embed_chunks, embed_question

__all__ = ["EmbeddedChunk", "EmbeddingConfig", "embed_chunks", "embed_question"]
