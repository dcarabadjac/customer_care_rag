"""Cohere query embeddings for RAGAS Answer Relevancy on Bedrock."""
import asyncio
import os
from functools import cached_property

from ragas.embeddings.base import BaseRagasEmbedding

from embedding.providers import COHERE_MODEL, create_embeddings

DIMENSIONS = 1536


def embedding_region():
    return os.getenv("BEDROCK_REGION") or "eu-north-1"


class BedrockRelevancyEmbeddings(BaseRagasEmbedding):
    def __init__(self, provider=None):
        super().__init__()
        self._provider = provider

    @cached_property
    def provider(self):
        return self._provider if self._provider is not None else create_embeddings(
            COHERE_MODEL, dimensions=DIMENSIONS, aws_region=embedding_region())

    def embed_text(self, text, **kwargs):
        return self.provider.embed_query(text)

    async def aembed_text(self, text, **kwargs):
        return await asyncio.to_thread(self.embed_text, text)

    def embed_texts(self, texts, **kwargs):
        return self.provider.embed_queries(texts)

    async def aembed_texts(self, texts, **kwargs):
        return await asyncio.to_thread(self.embed_texts, texts)
