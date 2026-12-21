import unittest
from retriever_eval.prepare_quality import metrics
from retriever_eval.export_quality import sample


class QualityTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(user_input="Q", reference_context_ids=["a", "b"], reference_contexts=["A", "B"],
                        evidence_ids=[[1], [2]], evidence=["first", "second"],
                        retrieved_context_ids=["x", "b", "a"], retrieved_contexts=["X", "B", "A"])

    def test_rank_and_coverage(self):
        self.assertEqual(metrics(self.row, 1)["mrr"], 0)
        self.assertEqual(metrics(self.row, 2)["complete"], 0)
        self.assertEqual(metrics(self.row, 2)["recall"], .5)
        result = metrics(self.row, 3)
        self.assertEqual(result["mrr"], .5)
        self.assertEqual(result["complete"], 1)
        self.assertAlmostEqual(result["map"], (.5 + 2/3)/2)
        self.assertLess(result["ndcg"], 1)

    def test_alternatives_and_cutoff(self):
        self.row.update(evidence=["one"], evidence_ids=[[1], [1]])
        self.assertEqual(metrics(self.row, 2)["complete"], 1)
        self.assertEqual(metrics(self.row, 2)["recall"], .5)
        result = sample(self.row, "Answer", 2)
        self.assertEqual(result["retrieved_context_ids"], ["x", "b"])
        self.assertEqual(result["retrieved_contexts"], ["X", "B"])
        self.assertNotIn("response", result)
