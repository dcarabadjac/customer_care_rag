"""Qdrant adapter for precomputed embeddings."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING

from qdrant_client import models

from chunking import Chunk
from embedding import EmbeddedChunk

from .base import SearchHit
from .romanian import normalized_ro_text

if TYPE_CHECKING:
    from qdrant_client import QdrantClient


CHUNK_PAYLOAD = ["id", "embedding_text", "metadata"]
NORMALIZED_TEXT = "bm25_ro_simplemma_v1"
STANZA_TEXT = "bm25_ro_stanza_lemmas_v1"


class MissingRomanianIndex(Exception):
    pass


class MissingStanzaIndex(Exception):
    pass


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
        return self._search_text(text, field="embedding_text", limit=limit, k=k, b=b)

    def ensure_romanian_index(self) -> None:
        self.client.create_payload_index(
            collection_name=self.collection_name, field_name=NORMALIZED_TEXT,
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT, tokenizer=models.TokenizerType.WHITESPACE,
                lowercase=False, scoring=True,
            ), wait=True,
        )

    def backfill_romanian_index(self) -> int:
        offset = None
        updated = 0
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name, offset=offset, limit=128,
                with_payload=["embedding_text", NORMALIZED_TEXT], with_vectors=False,
            )
            operations = []
            for point in points:
                payload = point.payload or {}
                original = payload.get("embedding_text")
                if not isinstance(original, str):
                    raise ValueError(f"Point {point.id!r} has no embedding_text payload")
                value = normalized_ro_text(original)
                if payload.get(NORMALIZED_TEXT) != value:
                    operations.append(models.SetPayloadOperation(
                        set_payload=models.SetPayload(points=[point.id], payload={NORMALIZED_TEXT: value})
                    ))
            if operations:
                self.client.batch_update_points(self.collection_name, operations, wait=True)
                updated += len(operations)
            if offset is None:
                break
        self.ensure_romanian_index()
        return updated

    def search_romanian_keywords(self, text: str, *, limit: int, k: float = 1.2, b: float = 0.75) -> list[Chunk]:
        if NORMALIZED_TEXT not in self.client.get_collection(self.collection_name).payload_schema:
            raise MissingRomanianIndex(self.collection_name)
        normalized = normalized_ro_text(text)
        if not normalized:
            return []
        return self._search_text(normalized, field=NORMALIZED_TEXT, limit=limit, k=k, b=b)

    def backfill_stanza_index(self, *, refresh=False) -> int:
        from .stanza_romanian import stanza_lemma_text

        offset = None
        updated = 0
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name, offset=offset, limit=32,
                with_payload=["embedding_text", STANZA_TEXT], with_vectors=False,
            )
            operations = []
            for point in points:
                payload = point.payload or {}
                original = payload.get("embedding_text")
                if not isinstance(original, str):
                    raise ValueError(f"Point {point.id!r} has no embedding_text payload")
                if STANZA_TEXT in payload and not refresh:
                    continue
                value = stanza_lemma_text(original)
                operations.append(models.SetPayloadOperation(
                    set_payload=models.SetPayload(points=[point.id], payload={STANZA_TEXT: value})
                ))
            if operations:
                self.client.batch_update_points(self.collection_name, operations, wait=True)
                updated += len(operations)
            if offset is None:
                break
        self.client.create_payload_index(
            collection_name=self.collection_name, field_name=STANZA_TEXT,
            field_schema=models.TextIndexParams(type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.WHITESPACE, lowercase=False, scoring=True),
            wait=True,
        )
        return updated

    def search_stanza_keywords(self, text: str, *, limit: int, prepared: bool = False, k: float = 1.2, b: float = 0.75) -> list[Chunk]:
        from .stanza_romanian import stanza_lemma_text

        if STANZA_TEXT not in self.client.get_collection(self.collection_name).payload_schema:
            raise MissingStanzaIndex(self.collection_name)
        normalized = text if prepared else stanza_lemma_text(text)
        if not normalized:
            return []
        return self._search_text(normalized, field=STANZA_TEXT, limit=limit, k=k, b=b)

    def _search_text(self, text, *, field, limit, k, b) -> list[Chunk]:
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
            using=field,
            limit=limit,
            with_payload=CHUNK_PAYLOAD,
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
        use_stanza = STANZA_TEXT in self.client.get_collection(self.collection_name).payload_schema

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
                        NORMALIZED_TEXT: normalized_ro_text(chunk.embedding_text),
                        "metadata": chunk.metadata,
                    },
                )
            )
            if use_stanza:
                from .stanza_romanian import stanza_lemma_text

                points[-1].payload[STANZA_TEXT] = stanza_lemma_text(chunk.embedding_text)

        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)

    def search(self, vector: list[float], *, limit: int = 5) -> list[SearchHit]:
        """Return hits with their original chunks and similarity scores."""
        points = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=limit,
            with_payload=CHUNK_PAYLOAD,
        )

        results = []
        for point in points.points:
            if point.payload is None:
                raise ValueError(f"Point {point.id!r} is missing its chunk payload")
            results.append(SearchHit(chunk=Chunk(**point.payload), score=point.score))

        return results
