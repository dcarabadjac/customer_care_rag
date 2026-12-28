import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from retriever_eval.database import QuestionDB
from retriever_eval.factual_trace import factual_trace, run_trace
from retriever_eval.judge import DEFAULT_JUDGE


class FakeJudge:
    async def agenerate(self, prompt, schema):
        return schema(required_facts=[dict(fact="Fee is 2 EUR", covered=True,
                                          answer_quote="Fee is 2 EUR.", reason="Matches")],
                      answer_claims=[dict(claim="Fee is 2 EUR", verdict="supported",
                                          evidence_quote="Fee is 2 EUR.", reason="Matches")])


@asynccontextmanager
async def fake_judge(model):
    yield FakeJudge()


class FactualTraceTest(TestCase):
    @patch("retriever_eval.factual_trace.generation_judge_llm", fake_judge)
    def test_records_direct_judgment(self):
        result = asyncio.run(run_trace("Fee is 2 EUR.", "Fee is 2 EUR.", DEFAULT_JUDGE))
        self.assertEqual(result["score"], 1)
        self.assertEqual(len(result["steps"]), 1)
        self.assertEqual(result["steps"][0]["output"]["judgment"]["answer_claims"][0]["reason"], "Matches")

    @patch("retriever_eval.factual_trace.evaluate_generation", return_value={"answer": "Fee is 2 EUR."})
    @patch("retriever_eval.factual_trace.generation_judge_llm", fake_judge)
    def test_trace_cache_and_offline(self, evaluate):
        with TemporaryDirectory() as tmp:
            search = Mock(database=QuestionDB(Path(tmp) / "eval.sqlite3"))
            case = dict(id="q", question="Fee?", reference="Fee is 2 EUR.")
            args = (case, "gold", search, None)
            self.assertIn("error", factual_trace(*args, judge=DEFAULT_JUDGE))
            trace = factual_trace(*args, judge=DEFAULT_JUDGE, online=True)
            self.assertEqual(trace, factual_trace(*args, judge=DEFAULT_JUDGE))
            self.assertTrue(all(call.kwargs["online"] is False for call in evaluate.call_args_list))
