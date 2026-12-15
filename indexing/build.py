"""Build a persistent Qdrant index from a chunk export."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from chunking import Chunk
from embedding import embed_chunks

if TYPE_CHECKING:
    from embedding import EmbeddingConfig
    from vector_store.qdrant import QdrantVectorStore


logger = logging.getLogger(__name__)


def build_index(
    chunks_path: Path,
    store: QdrantVectorStore,
    model: EmbeddingConfig,
    *,
    batch_size: int = 64,
) -> int:
    """Build a new index and return the number of indexed chunks."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    chunks = []
    with chunks_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue

            record = json.loads(line)
            chunks.append(Chunk(**record))


    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    if store.client.collection_exists(store.collection_name):
        raise ValueError(f"Collection {store.collection_name} already exists")

    store.create_collection(model.dimensions)
    indexed_count = 0
    try:
        store.ensure_keyword_index()
        store.ensure_romanian_index()
        for batch_start in range(0, len(chunks), batch_size):
            batch = chunks[batch_start : batch_start + batch_size]
            embed_batch = embed_chunks(batch, model.embeddings)
            store.upsert(embed_batch)
            indexed_count += len(embed_batch)
    except (Exception, KeyboardInterrupt):
        try:
            store.delete_collection()
        except Exception:
            logger.exception("Could not remove incomplete collection %r", store.collection_name)
        raise
    return indexed_count
