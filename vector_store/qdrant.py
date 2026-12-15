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

    def ensure_keyword_index(self) -> None:
        """Prepare the BM25 index on the chunk text stored in Qdrant."""
        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="embedding_text",
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                scoring=True,
            ),
            wait=True,
        )

    def search_keywords(
        self, text: str, *, limit: int, k: float = 1.2, b: float = 0.75
    ) -> list[Chunk]:
        """Return chunks in lexical relevance order using Qdrant's BM25 index."""
        if not k >= 0:
            raise ValueError("BM25 k must be non-negative")
        if not 0 <= b <= 1:
            raise ValueError("BM25 b must be between 0 and 1")

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=models.TextQuery(
                text=models.TextQueryInput(
                    query=text,
                    scoring=models.Bm25Scoring(bm25=models.Bm25Params(k=k, b=b)),
                )
            ),
            using="embedding_text",
            limit=limit,
            with_payload=True,
        )
        chunks = []
        for point in response.points:
            if point.payload is None:
                raise ValueError(f"Point {point.id!r} is missing its chunk payload")
            chunks.append(Chunk(**point.payload))
        return chunks

    def create_collection(self, vector_size: int) -> None:
        """Create a new collection and let Qdrant reject a duplicate name."""
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )

    def delete_collection(self) -> None:
        """Delete the collection bound to this adapter."""
        if not self.client.delete_collection(self.collection_name):
            raise RuntimeError(f"Qdrant could not delete collection {self.collection_name!r}")

    def ensure_collection(self, vector_size: int) -> None:
        """Create the collection or validate its vector configuration."""
        if not self.client.collection_exists(self.collection_name):
            self.create_collection(vector_size)
            return

        distance = models.Distance.COSINE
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

    def upsert(self, embedded_chunks: Sequence[EmbeddedChunk]) -> None:
        points = []

        for embedded_chunk in embedded_chunks:
            chunk = embedded_chunk.chunk
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk.id))

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=embedded_chunk.vector,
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
