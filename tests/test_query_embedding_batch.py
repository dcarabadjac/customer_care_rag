from unittest import TestCase
from unittest.mock import Mock

from embedding.providers import BedrockCohereEmbeddings, COHERE_MODEL, TITAN_MODEL
from retriever_eval.__main__ import Search


class QueryBatchTests(TestCase):
    def test_cohere_queries_use_search_query_and_preserve_order(self):
        provider = BedrockCohereEmbeddings(Mock(), COHERE_MODEL, 2)
        provider._embed = Mock(return_value=[[1, 2], [3, 4]])
        self.assertEqual(provider.embed_queries(['q1', 'q2']), [[1, 2], [3, 4]])
        provider._embed.assert_called_once_with(['q1', 'q2'], 'search_query')

    def test_prefetch_maps_vectors_to_questions_and_reuses_cache(self):
        search = Search('url', {}, COHERE_MODEL)
        provider = Mock()
        provider.embed_queries.return_value = [[1], [2]]
        search._embedding_client = Mock(return_value=provider)
        search.prefetch_embeddings(['q1', 'q2', 'q1'])
        self.assertEqual(search.embed_query('q2'), [2])
        self.assertEqual(search.embed_query('q1'), [1])
        provider.embed_queries.assert_called_once_with(['q1', 'q2'])
        provider.embed_query.assert_not_called()

    def test_openai_batch_and_titan_single_request_fallback(self):
        for model in ('text-embedding-3-small', TITAN_MODEL):
            with self.subTest(model=model):
                search = Search('url', {}, model)
                provider = Mock()
                provider.embed_documents.return_value = [[1], [2]]
                provider.embed_query.side_effect = [[1], [2]]
                search._embedding_client = Mock(return_value=provider)
                search.prefetch_embeddings(['q1', 'q2'])
                self.assertEqual(search.embed_query('q2'), [2])
                if model == TITAN_MODEL:
                    self.assertEqual(provider.embed_query.call_count, 2)
                    provider.embed_documents.assert_not_called()
                else:
                    provider.embed_documents.assert_called_once_with(['q1', 'q2'])
                    provider.embed_query.assert_not_called()

    def test_incomplete_batch_does_not_pollute_cache(self):
        search = Search('url', {}, COHERE_MODEL)
        provider = Mock()
        provider.embed_queries.return_value = [[1]]
        search._embedding_client = Mock(return_value=provider)
        with self.assertRaises(ValueError):
            search.prefetch_embeddings(['q1', 'q2'])
        self.assertFalse(search.embedding_cache)
