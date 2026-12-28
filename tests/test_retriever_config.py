from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from retriever_eval.database import QuestionDB
from retriever_eval.retriever_config import RetrieverConfig, snapshot


class RetrieverConfigTest(TestCase):
    def test_validation(self):
        config = RetrieverConfig(strategy="section_with_parent")
        with self.assertRaises(ValueError):
            replace(config, strategy="section")
        with self.assertRaises(ValueError):
            replace(config, pipeline="agentic", rerank_mode="oracle")
        with self.assertRaises(ValueError):
            replace(config, per_subquestion=10)

    def test_top_k_is_prefix_of_same_saved_snapshot(self):
        with TemporaryDirectory() as tmp:
            db = QuestionDB(Path(tmp) / "test.sqlite3")
            hits = [{"chunk": {"id": str(i), "embedding_text": str(i),
                               "metadata": {"source": "doc", "pages": [1]}}} for i in range(10)]
            search = Mock(return_value=hits)
            search.database = db
            case = dict(id="q", question="Question?", kind="text")
            config = RetrieverConfig(pipeline="standard", method="semantic", rerank_mode="off")
            with patch("retriever_eval.retriever_config.fingerprint", return_value="same"):
                fp, first = snapshot(case, search, None, replace(config, top_k=5), online=True)
                fp2, second = snapshot(case, search, None, config, online=False)
            self.assertEqual(fp, fp2)
            self.assertEqual(first, second[:5])
            self.assertEqual(len(second), 10)
            search.assert_called_once()

    def test_generation_uses_shared_settings_and_can_build_snapshot(self):
        from retriever_eval.generation_eval import evaluate_generation
        with TemporaryDirectory() as tmp:
            search = Mock()
            search.database = QuestionDB(Path(tmp) / "test.sqlite3")
            config = RetrieverConfig(embedding_model="model", reranker="amazon")
            hit = {"chunk": {"id": "p", "embedding_text": "One.",
                             "metadata": {"source": "doc", "pages": [1]}}}
            case = dict(id="q", question="How many?")
            with patch("retriever_eval.retriever_config.snapshot", return_value=("fp", [hit])) as snapshot, \
                 patch("retriever_eval.generation_eval.generate", return_value="One [1]"):
                result = evaluate_generation(case, "v2", search, Mock(), online=True,
                                             generate_only=True, strategy=config.strategy,
                                             reranker_name=config.reranker, retriever_config=config)
            self.assertEqual(result["answer"], "One [1]")
            self.assertTrue(snapshot.call_args.kwargs["online"])
            self.assertEqual(result["passages"][0]["id"], "p")
