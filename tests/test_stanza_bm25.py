from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from vector_store.stanza_romanian import stanza_lemma_text
from vector_store.qdrant import STANZA_TEXT, QdrantVectorStore


class StanzaBM25Tests(TestCase):
    def test_wifi_is_preserved_in_queries_and_documents(self):
        def pipeline(text):
            return SimpleNamespace(sentences=[SimpleNamespace(words=[
                SimpleNamespace(text=word, lemma='corrupted' if word.isdigit() else word, upos='NUM' if word.isdigit() else 'NOUN')
                for word in text.split()])])
        stanza_lemma_text.cache_clear()
        with patch('vector_store.stanza_romanian._pipeline', return_value=pipeline):
            self.assertEqual(stanza_lemma_text('Wi-Fi public și Wi‑Fi'), 'wi-fi public wi-fi')
            self.assertEqual(stanza_lemma_text('Wi-Fi 9876543210123456789'), 'wi-fi corrupted')
        stanza_lemma_text.cache_clear()

    def test_chunks_use_stanza_lemma_without_stemming(self):
        words = [SimpleNamespace(text='reemiterii', lemma='reemitere', upos='NOUN')]
        doc = SimpleNamespace(sentences=[SimpleNamespace(words=words)])
        stanza_lemma_text.cache_clear()
        with patch('vector_store.stanza_romanian._pipeline', return_value=lambda text: doc):
            self.assertEqual(stanza_lemma_text('reemiterii'), 'reemitere')
        stanza_lemma_text.cache_clear()

    def test_currency_codes_are_not_lemmatized(self):
        def pipeline(text):
            return SimpleNamespace(sentences=[SimpleNamespace(words=[
                SimpleNamespace(text=word, lemma='wrong', upos='NUM') for word in text.split()])])
        stanza_lemma_text.cache_clear()
        with patch('vector_store.stanza_romanian._pipeline', return_value=pipeline):
            self.assertEqual(stanza_lemma_text('MDL EUR USD RON CHF UAH mdl'),
                             'mdl eur usd ron chf uah mdl')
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
