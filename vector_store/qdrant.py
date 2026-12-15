"""Qdrant adapter for precomputed embeddings."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING

from qdrant_client import models

from chunking import Chunk
from embedding import EmbeddedChunk

from .base import SearchHit

if TYPE_CHECKING:
    from qdrant_client import QdrantClient


class QdrantVectorStore:
    def __init__(self, client: QdrantClient, collection_name: str) -> None:
        self.client = client
        self.collection_name = collection_name

    def ensure_collection(self, vector_size: int) -> None:
        """Create the collection or validate its vector configuration."""
        distance = models.Distance.COSINE
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(size=vector_size, distance=distance),
            )
            return

        vectors = self.client.get_collection(self.collection_name).config.params.vectors
        if (
            not isinstance(vectors, models.VectorParams)
            or vectors.size != vector_size
            or vectors.distance != distance
        ):
            raise ValueError(
                f"Collection {self.collection_name!r} must use one unnamed "
                f"{distance.value} vector of size {vector_size}. Found: {vectors!r}"
            )

    def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None:
        points = []

        for embedded in chunks:
            chunk = embedded.chunk
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.id))

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=embedded.vector,
                    payload={
                        "id": chunk.id,
                        "embedding_text": chunk.embedding_text,
                        "metadata": chunk.metadata,
                    },
                )
            )

        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)

    def search(self, vector: list[float], *, limit: int = 5) -> list[SearchHit]:
        """Return hits with their original chunks and similarity scores."""
        points = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=limit,
            with_payload=True,
        )

        results = []
        for point in points.points:
            if point.payload is None:
                raise ValueError(f"Point {point.id!r} is missing its chunk payload")
            results.append(SearchHit(chunk=Chunk(**point.payload), score=point.score))

        return results
