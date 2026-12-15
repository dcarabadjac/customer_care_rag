from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from vector_store.stanza_romanian import stanza_lemma_text
from vector_store.qdrant import STANZA_TEXT, QdrantVectorStore


class StanzaBM25Tests(TestCase):
    def test_chunks_use_stanza_lemma_without_stemming(self):
        words = [SimpleNamespace(text='reemiterii', lemma='reemitere', upos='NOUN')]
        doc = SimpleNamespace(sentences=[SimpleNamespace(words=words)])
        stanza_lemma_text.cache_clear()
        with patch('vector_store.stanza_romanian._pipeline', return_value=lambda text: doc):
            self.assertEqual(stanza_lemma_text('reemiterii'), 'reemitere')
        stanza_lemma_text.cache_clear()

    def test_search_queries_index_with_llm_lemma_tokens(self):
        client = Mock()
        client.get_collection.return_value.payload_schema = {STANZA_TEXT: object()}
        client.query_points.return_value.points = []
        store = QdrantVectorStore(client, 'test')
        with patch('vector_store.stanza_romanian.stanza_lemma_text', return_value='reemitere card') as normalize:
            store.search_stanza_keywords('reemiterii cardului', limit=5)
        normalize.assert_called_once_with('reemiterii cardului')
        self.assertEqual(client.query_points.call_args.kwargs['using'], STANZA_TEXT)
        self.assertEqual(client.query_points.call_args.kwargs['query'].text.query, 'reemitere card')
