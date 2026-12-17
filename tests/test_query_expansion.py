from unittest import TestCase
from unittest.mock import Mock, patch

from chunking import Chunk
from retriever_eval.query_expansion import _expand, expand_question


class QueryExpansionTests(TestCase):
    def test_llm_receives_only_question_and_caches_result(self):
        model = Mock()
        model.invoke.return_value.content = 'Reemiterea cardului; reemitere'
        _expand.cache_clear()
        with patch('langchain_openai.ChatOpenAI', return_value=model):
            first = expand_question('Cum reemit cardul?')
            second = expand_question('Cum reemit cardul?')
        self.assertEqual(first, second)
        model.invoke.assert_called_once()
        self.assertEqual(model.invoke.call_args.args[0][1], ('human', 'Cum reemit cardul?'))
        _expand.cache_clear()

    def test_search_uses_only_expanded_query(self):
        from retriever_eval.__main__ import Search

        store = Mock()
        store.search_stanza_keywords.return_value = [Chunk('expanded', 'text', {})]
        client = Mock()
        client.collection_exists.return_value = True
        details = {}
        search = Search('http://localhost:6333', {'section': 'test'}, 'model')
        with patch('retriever_eval.__main__.lemmas', return_value='lemma'), \
             patch('qdrant_client.QdrantClient', return_value=client), \
             patch('vector_store.qdrant.QdrantVectorStore', return_value=store), \
             patch('retriever_eval.__main__.expand_question', return_value='reemitere card'):
            results = search('reemit card', 'section', 'bm25_stanza_llm', expansion_result=details)
        self.assertEqual([hit['chunk']['id'] for hit in results], ['expanded'])
        self.assertEqual([call.args[0] for call in store.search_stanza_keywords.call_args_list],
                         ['lemma'])
        self.assertEqual(details['expanded_question'], 'reemitere card')

    def test_hybrid_and_rrf_embed_original_and_search_lemmas(self):
        from retriever_eval.__main__ import Search
        from vector_store import SearchHit

        chunk = Chunk('id', 'text', {})
        store = Mock()
        store.search.return_value = [SearchHit(chunk=chunk, score=0.9)]
        store.search_stanza_keywords.return_value = [chunk]
        client = Mock()
        client.collection_exists.return_value = True
        search = Search('http://localhost:6333', {'section': 'test'}, 'model')
        search.embed_query = Mock(return_value=[1.0])
        with patch('retriever_eval.__main__.lemmas', return_value='lemma'), \
             patch('qdrant_client.QdrantClient', return_value=client), \
             patch('vector_store.qdrant.QdrantVectorStore', return_value=store), \
             patch('retriever_eval.__main__.expand_question', return_value='reemitere card'):
            search('reemit card', 'section', 'hybrid_stanza_llm')
            search('reemit card', 'section', 'hybrid_stanza_llm', rrf_values=[10, 60])
        self.assertEqual([call.args[0] for call in search.embed_query.call_args_list],
                         ['reemit card', 'reemit card'])
        self.assertEqual([call.args[0] for call in store.search_stanza_keywords.call_args_list],
                         ['lemma', 'lemma'])
