from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from chunking import Chunk
from embedding import EmbeddedChunk
from vector_store.qdrant import NORMALIZED_TEXT, QdrantVectorStore
from vector_store.romanian import normalize_ro_for_bm25


class RomanianNormalizationTests(TestCase):
    def test_stopwords_diacritics_and_lemmas(self):
        self.assertEqual(normalize_ro_for_bm25('ȘI în CONTRACTUL contractele 2026 IDNP'),
                         ['contract', 'contract', '2026', 'idnp'])
        self.assertEqual(normalize_ro_for_bm25('închiriere'), normalize_ro_for_bm25('inchiriere'))
        self.assertEqual(normalize_ro_for_bm25('Condiţiile'), normalize_ro_for_bm25('Condițiile'))

    def test_hyphenated_terms_and_negation(self):
        self.assertEqual(normalize_ro_for_bm25('SMS-notificări'),
                         normalize_ro_for_bm25('SMS-notificare'))
        self.assertTrue(normalize_ro_for_bm25('nu nici fără'))

    def test_index_and_query_share_normalization_and_original_payload(self):
        client = Mock()
        client.get_collection.return_value.payload_schema = {}
        store = QdrantVectorStore(client, 'fixture')
        text = 'Contractul de închiriere.'
        chunk = Chunk('id', text, {'pages': [1]})
        store.upsert([EmbeddedChunk(chunk, [1.0])])
        payload = client.upsert.call_args.kwargs['points'][0].payload
        self.assertEqual(payload['embedding_text'], text)
        client.get_collection.return_value.payload_schema = {NORMALIZED_TEXT: object()}
        client.query_points.return_value.points = [SimpleNamespace(payload={
            'id': chunk.id, 'embedding_text': text, 'metadata': chunk.metadata,
        })]
        self.assertEqual(store.search_romanian_keywords('contractele închiriere', limit=5), [chunk])
        query = client.query_points.call_args.kwargs['query'].text.query
        self.assertEqual(query, payload[NORMALIZED_TEXT])
