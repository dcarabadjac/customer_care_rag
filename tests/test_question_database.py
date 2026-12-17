import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from embedding.providers import COHERE_MODEL
from retriever_eval.database import QuestionDB
from retriever_eval.__main__ import Search, grade


class DatabaseTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "questions.sqlite3"
        self.source = self.path.with_suffix(".jsonl")
        self.case = dict(id="q", question="card?", language="ro", kind="text",
                         expected_document="doc", expected_pages=[1], evidence=["card"],
                         expected_chunks={"section": [dict(id="c", evidence_ids=[1], text="card")],
                                          "paragraph": []})
        self.db = QuestionDB(self.path)
        self.import_case()

    def import_case(self):
        self.source.write_text(json.dumps(self.case), encoding="utf8")
        self.assertEqual(self.db.load(self.source), {"q": self.case})

    def search(self):
        return Search("url", {"section": "test"}, COHERE_MODEL, dimensions=2,
                      database=QuestionDB(self.path))

    def test_restart_uses_prepared_inputs_and_vector(self):
        search = self.search()
        with patch("retriever_eval.query_expansion._expand", return_value="expanded"), \
             patch("vector_store.stanza_romanian.stanza_lemma_text", return_value="lemma"):
            self.assertEqual(search.prepare("q", "card?", "hybrid_stanza_llm"), ("expanded", "lemma"))
        provider = Mock()
        provider.embed_queries.return_value = [[0.5, 1.0]]
        search._embedding_client = Mock(return_value=provider)
        search.prepare_batch({"q": self.case}, ["q"], "hybrid_stanza_llm")
        provider.embed_queries.assert_called_once_with(["card?"])
        self.source.unlink()
        self.assertEqual(QuestionDB(self.path).load()["q"], self.case)
        search = self.search()
        search._embedding_client = Mock(side_effect=AssertionError)
        with patch("retriever_eval.query_expansion._expand", side_effect=AssertionError), \
             patch("vector_store.stanza_romanian.stanza_lemma_text", side_effect=AssertionError), \
             patch("qdrant_client.QdrantClient"), \
             patch("vector_store.qdrant.QdrantVectorStore") as store:
            store.return_value.search.return_value = []
            store.return_value.search_stanza_keywords.return_value = []
            search.prepare_batch({"q": self.case}, ["q"], "hybrid_stanza_llm")
            search("card?", "section", "hybrid_stanza_llm", question_id="q")
            store.return_value.search.assert_called_once_with([0.5, 1.0], limit=20)
            store.return_value.search_stanza_keywords.assert_called_once_with("lemma", prepared=True, limit=20)

    def test_reimport_and_invalidation(self):
        self.db.save_vectors([("q", "card?")], [[1, 2]], "model", 2)
        self.case["expected_chunks"]["section"][0]["id"] = "new"
        self.import_case()
        case = self.db.load()["q"]
        self.assertTrue(grade(case, "section", [{"chunk": {"id": "new"}}])["complete"])
        self.assertEqual(self.db.vector("q", "card?", "model", 2), [1, 2])
        self.assertIsNone(self.db.vector("q", "card?", "other", 2))
        self.assertIsNone(self.db.vector("q", "card?", "model", 3))
        self.case["question"] = "other?"
        self.import_case()
        self.assertIsNone(self.db.vector("q", "card?", "model", 2))

    def test_bad_import_rolls_back(self):
        self.source.write_text(json.dumps(self.case) + "\n{")
        with self.assertRaises(ValueError):
            self.db.load(self.source)
        self.assertEqual(self.db.load()["q"], self.case)
