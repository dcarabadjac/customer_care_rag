import asyncio
import os
from unittest import TestCase
from unittest.mock import Mock, patch

from embedding.providers import COHERE_MODEL
from retriever_eval.relevancy_embeddings import BedrockRelevancyEmbeddings


class RelevancyEmbeddingsTest(TestCase):
    @patch.dict(os.environ, BEDROCK_REGION="eu-north-1")
    @patch("retriever_eval.relevancy_embeddings.create_embeddings")
    def test_queries_use_cohere_bedrock(self, create):
        provider = Mock()
        provider.embed_query.return_value = [1., 0.]
        provider.embed_queries.return_value = [[0., 1.]]
        create.return_value = provider
        embeddings = BedrockRelevancyEmbeddings()
        self.assertEqual(asyncio.run(embeddings.aembed_text("question")), [1., 0.])
        self.assertEqual(asyncio.run(embeddings.aembed_texts(["generated"])), [[0., 1.]])
        create.assert_called_once_with(COHERE_MODEL, dimensions=1536, aws_region="eu-north-1")
        provider.embed_queries.assert_called_once_with(["generated"])
