from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from retrieval.reranker import CohereReranker, LocalReranker, RerankError
from retriever_eval.database import QuestionDB
from retriever_eval.statistics import StatisticsCache


def hits(*texts):
    return [{"chunk": {"embedding_text": text, "id": i}, "score": 1 / (i + 1)}
            for i, text in enumerate(texts)]


class LocalRerankerTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = QuestionDB(Path(tmp.name) / "questions.sqlite3")
        self.ranker = LocalReranker(self.db)

    def test_persistent_scores_deduplication_and_stable_ties(self):
        self.ranker._score = Mock(return_value=[-2, 4])
        result = self.ranker.rank("q", hits("first", "second", "second"), 2)
        self.ranker._score.assert_called_once_with("q", ["first", "second"])
        self.assertEqual([item["original_rank"] for item in result], [2, 3])
        self.assertEqual(result[0]["score"], 0.5)
        restarted = LocalReranker(self.db)
        restarted._score = Mock(side_effect=AssertionError)
        self.assertEqual(restarted.rank("q", hits("second", "first"), 1)[0]["rerank_score"], 4)
        restarted._score = Mock(return_value=[1])
        restarted.rank("q", hits("new", "first"), 1)
        restarted._score.assert_called_once_with("q", ["new"])
        restarted.rank("other", hits("first"), 1)
        restarted._score.assert_called_with("other", ["first"])

    def test_invalid_scores_not_saved(self):
        self.ranker._score = Mock(return_value=[float("nan")])
        with self.assertRaises(RerankError):
            self.ranker.rank("q", hits("text"), 1)
        with self.db.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM reranker_scores").fetchone()[0], 0)

    def test_statistics_separate_candidate_counts(self):
        cache = StatisticsCache(self.db, {})
        settings = ("local", "collection", "section", "hybrid", "model", 1536, 1)
        self.assertEqual(cache.key(*settings), cache.key(*settings, 0))
        self.assertEqual(len({cache.key(*settings, n) for n in (0, 10, 20, 30, 50)}), 5)
        self.assertNotEqual(cache.key(*settings, 20), cache.key(*settings, 20, CohereReranker.version))

    @patch.dict('os.environ', {'BEDROCK_KEY': 'test-key'})
    @patch('requests.post')
    def test_cohere_ranks_and_validates_results(self, post):
        post.return_value.json.return_value = {'results': [{'index': 1, 'relevance_score': 0.9}]}
        result = CohereReranker().rank('question', hits('first', 'second'), 1)
        self.assertEqual(result[0]['original_rank'], 2)
        self.assertEqual(post.call_args.kwargs['json']['documents'], ['first', 'second'])
        self.assertEqual(post.call_args.kwargs['headers']['Authorization'], 'Bearer test-key')
        post.return_value.json.return_value = {'results': [{'index': 3, 'relevance_score': 0.9}]}
        with self.assertRaises(RerankError):
            CohereReranker().rank('question', hits('first', 'second'), 1)
