from unittest import TestCase

from retriever_eval.relevancy_judge import RelevancyJudgment, calculate_relevancy


class RelevancyJudgeTest(TestCase):
    def test_coverage_and_digression(self):
        judgment = RelevancyJudgment(
            parts=[dict(request="Fee", coverage="full", reason="Answered"),
                   dict(request="When", coverage="missing", reason="Absent")],
            digression="substantial", reason="Unrequested product details")
        result = calculate_relevancy(judgment)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["score"], 0.35)

    def test_no_parts_does_not_get_full_score(self):
        result = calculate_relevancy(RelevancyJudgment(parts=[], digression="none", reason="Empty"))
        self.assertEqual(result["score"], 0)
