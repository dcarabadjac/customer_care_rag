import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import AsyncMock, Mock, patch

from retriever_eval.database import QuestionDB
from retriever_eval.generation_eval import evaluate_generation, context_for


class GenerationTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.search = Mock(database=QuestionDB(Path(tmp.name) / "eval.db"),
                           collections={"paragraph": "col"}, embedding_model="model",
                           dimensions=1536, qdrant_url="localhost")
        self.case = dict(id="q", question="How many?", expected_document="doc",
                         expected_chunks={"paragraph": [dict(id="p", text="One.", pages=[1])]})

    def test_offline(self):
        for source in ("gold", "retrieved"):
            result = evaluate_generation(self.case, source, self.search, None)
            self.assertNotIn("answer", result)
            self.assertEqual(bool(result.get("passages")), source == "gold")
        self.search.assert_not_called()

    @patch("retriever_eval.generation_eval.route_batch", return_value={"routes": {"q": "general"}})
    def test_context(self, route):
        rank = Mock()
        rank.rank.return_value = [{"chunk": dict(id="x", embedding_text="Two.",
                                  metadata={"source": "doc", "pages": [2]})}]
        context, passages, _ = context_for(self.case, "retrieved", self.search, rank)
        self.assertEqual(context.text, "[1] Two.")
        self.assertEqual(passages[0]["text"], "Two.")
        self.assertEqual(self.search.call_args.kwargs["limit"], 20)

    @patch.dict(os.environ, OPENAI_API_KEY="offline", RAGAS_DO_NOT_TRACK="true")
    @patch("retriever_eval.generation_eval.generate", return_value="One [1]")
    def test_ragas_with_local_responses(self, generate):
        from ragas.embeddings.openai_provider import OpenAIEmbeddings
        from ragas.llms import llm_factory
        from openai import AsyncOpenAI
        llm = llm_factory("gpt-4.1-mini", client=AsyncOpenAI(api_key="offline"))

        async def predict(prompt, schema):
            if schema.__name__ == "StatementGeneratorOutput":
                return schema(statements=["One."])
            if schema.__name__ == "NLIStatementOutput":
                return schema(statements=[dict(statement="One.", reason="Direct", verdict=1)])
            return schema(question="How many?", noncommittal=0)

        with patch("ragas.llms.llm_factory", return_value=llm), \
             patch.object(llm, "agenerate", side_effect=predict), \
             patch.object(OpenAIEmbeddings, "aembed_text", AsyncMock(return_value=[1., 0.])), \
             patch.object(OpenAIEmbeddings, "aembed_texts", AsyncMock(return_value=[[1., 0.]] * 3)):
            result = evaluate_generation(self.case, "gold", self.search, None, online=True)
            self.assertNotIn("error", result)
            self.assertEqual(result["scores"], {"faithfulness": 1., "relevancy": 1.})
            self.assertEqual(result, evaluate_generation(self.case, "gold", self.search, None))
            self.assertNotIn("answer", evaluate_generation(self.case, "retrieved", self.search, None))
            generate.assert_called_once()
