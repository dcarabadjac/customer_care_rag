from unittest import TestCase

from retriever_eval.__main__ import grade
from retriever_eval.noise import cached_top10


class TopTenTests(TestCase):
    case = {"evidence": ["A", "B"], "expected_document": "doc", "expected_chunks": {
        "paragraph": [{"id": "a", "evidence_ids": [1]}, {"id": "b", "evidence_ids": [2]}]}}

    def scores(self, positions):
        hits = [{"chunk": {"id": positions.get(i), "metadata": {"source": "other"}}}
                for i in range(1, 12)]
        return grade(self.case, "paragraph", hits)

    def test_cutoffs(self):
        result = self.scores({6: "a", 10: "b"})
        self.assertEqual(result["reciprocal_rank"], 0)
        self.assertAlmostEqual(result["reciprocal_rank_at_10"], 1/6)
        self.assertFalse(result["complete"])
        self.assertTrue(result["complete_at_10"])
        self.assertFalse(self.scores({1: "a", 11: "b"})["complete_at_10"])
        self.assertEqual(self.scores({11: "a"})["reciprocal_rank_at_10"], 0)

    def test_old_metrics(self):
        def old(hits):
            return {k:v for k,v in self.scores(hits).items() if k not in ("complete_at_10", "reciprocal_rank_at_10")}
        partial = cached_top10(old({6: "a"}), self.case, "paragraph")
        self.assertNotIn("complete_at_10", partial)
        self.assertAlmostEqual(partial["reciprocal_rank_at_10"], 1/6)
        self.assertFalse(cached_top10(old({}), self.case, "paragraph")["complete_at_10"])
        self.assertTrue(cached_top10(old({1: "a", 5: "b"}), self.case, "paragraph")["complete_at_10"])
        single = {"evidence": ["A"], "expected_chunks": {"paragraph": [{"evidence_ids": [1]}]}}
        self.assertTrue(cached_top10(old({10: "a"}), single, "paragraph")["complete_at_10"])
