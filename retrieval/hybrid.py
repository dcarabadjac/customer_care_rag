"""Scaffold for hybrid retrieval using reciprocal rank fusion."""

from __future__ import annotations

from collections import defaultdict
from heapq import nlargest
from typing import TYPE_CHECKING, Protocol
from vector_store import SearchHit
from embedding import embed_question

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings
    from chunking import Chunk
    from vector_store import VectorStore


DEFAULT_RRF_K = 60


class KeywordSearcher(Protocol):
    def __call__(self, text: str, *, limit: int) -> list[Chunk]:
        """Return unique chunks in order of lexical relevance."""
        ...

def rrf(rank, rrf_k:float|int) -> float | int :
    return 1/(rrf_k + rank)


def hybrid_search(
    question: str,
    model: Embeddings,
    store: VectorStore,
    keyword_search: KeywordSearcher,
    *,
    limit: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
    candidate_limit: int = 20,
) -> list[SearchHit]:
    """Rank chunks using their positions in the semantic and lexical results."""
    if rrf_k < 0:
        raise ValueError('`rrf_k` must not be negative')

    semantic_chunks, keyword_chunks = hybrid_candidates(
        question, model, store, keyword_search, candidate_limit=candidate_limit,
    )
    return fuse_rrf(semantic_chunks, keyword_chunks, limit=limit, rrf_k=rrf_k)


def hybrid_candidates(question, model, store, keyword_search, *, candidate_limit=20):
    """Retrieve the ranked semantic and lexical candidates once."""
    semantic_hits = store.search(embed_question(question, model), limit=candidate_limit)
    return [hit.chunk for hit in semantic_hits], keyword_search(question, limit=candidate_limit)


def fuse_rrf(semantic_chunks, keyword_chunks, *, limit, rrf_k):
    """Fuse existing candidate lists without performing retrieval."""
    score = defaultdict(float)
    chunks_by_id = {}
    for candidates in (semantic_chunks, keyword_chunks):
        for rank, chunk in enumerate(candidates, start=1):
            score[chunk.id] += rrf(rank, rrf_k)
            chunks_by_id[chunk.id] = chunk

    result = []
    for chunk in chunks_by_id.values():
        result.append(SearchHit(chunk=chunk, score=score[chunk.id]))

    return nlargest(limit, result, key=lambda hit: hit.score)
