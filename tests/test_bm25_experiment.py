import unittest
from unittest.mock import Mock, patch
from retriever_eval.__main__ import Search
from retriever_eval.ragas_quality import snapshot_fingerprint


class ExperimentTest(unittest.TestCase):
    def test_cache_keys_include_current_prompt_version(self):
        from hashlib import sha256
        import json
        q, config = "пример", ["collection"]
        legacy = sha256(json.dumps([q, config], sort_keys=True).encode()).hexdigest()
        current = snapshot_fingerprint(q, config, "current")
        self.assertNotEqual(current, legacy)
        with patch('retriever_eval.query_expansion.LEMMA_PROMPT', 'changed prompt'):
            self.assertNotEqual(snapshot_fingerprint(q, config, "current"), current)
        self.assertNotEqual(snapshot_fingerprint(q, config, "experimental"), legacy)

    def test_original_used_for_embedding(self):
        from chunking import Chunk
        from vector_store import SearchHit
        search = Search("http://localhost:6333", {"paragraph":"test"}, "model", dimensions=1536, database=Mock())
        search.embed_query = Mock(return_value=[1.0])
        store = Mock()
        store.search.return_value = [SearchHit(chunk=Chunk("id","text",{}),score=.9)]
        store.search_stanza_keywords.return_value = [Chunk("id","text",{})]
        client = Mock()
        client.collection_exists.return_value = True
        with patch("qdrant_client.QdrantClient",return_value=client), \
             patch("vector_store.qdrant.QdrantVectorStore",return_value=store), \
             patch("retriever_eval.test_bm25_expansion.prepare_test",return_value={"combined":"original synonym","stanza":"lemma"}):
            search("original","paragraph","hybrid_stanza_llm",question_id="q",bm25_preprocessing="experimental")
        search.embed_query.assert_called_once_with("original", question_id="q")
        self.assertEqual(store.search_stanza_keywords.call_args.args[0], "lemma")
