"""Entry points used to compose the Customer Care RAG pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from qdrant_client import QdrantClient

from generation import GeneratedAnswer, generate_answer
from parser_core import DocumentParser, ParsedDocument, PdfParser, parse_document
from parser_core.jsonl import read_parsed_documents
from parser_core.moldindconbank import MoldindconbankProfile
from retrieval import KeywordSearcher, hybrid_search
from retrieval.context import build_context
from vector_store import VectorStore
from vector_store.qdrant import QdrantVectorStore

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models.chat_models import BaseChatModel


__all__ = ["answer_from_qdrant", "answer_question", "parse_source", "read_parsed_documents"]


def parse_source(path: str | Path, *, source: str | None = None) -> ParsedDocument:
    """Read one source PDF using the extraction profile for this RAG project."""
    parser = DocumentParser([PdfParser(MoldindconbankProfile())])
    return parse_document(path, parser=parser, source=source)


def answer_question(
    question: str,
    *,
    embedding_model: Embeddings,
    chat_model: BaseChatModel,
    store: VectorStore,
    keyword_search: KeywordSearcher,
    max_chars: int = 8000,
) -> GeneratedAnswer:
    """Run retrieval and generation against already indexed data."""
    hits = hybrid_search(question, embedding_model, store, keyword_search)
    context = build_context(hits, max_chars=max_chars)
    return generate_answer(question, context, chat_model)


def answer_from_qdrant(
    question: str,
    *,
    qdrant_url: str,
    collection_name: str,
    embedding_model: Embeddings,
    chat_model: BaseChatModel,
    max_chars: int = 8000,
) -> GeneratedAnswer:
    """Run the RAG pipeline in Qdrant using the model that indexed the chunks."""
    client = QdrantClient(url=qdrant_url)
    try:
        if not client.collection_exists(collection_name):
            raise ValueError(
                f"Qdrant collection {collection_name!r} does not exist. "
                "Build it with python -m indexing first."
            )

        store = QdrantVectorStore(client, collection_name)
        keyword_search = store.search_keywords
        return answer_question(
            question,
            embedding_model=embedding_model,
            chat_model=chat_model,
            store=store,
            keyword_search=keyword_search,
            max_chars=max_chars,
        )
    finally:
        client.close()
