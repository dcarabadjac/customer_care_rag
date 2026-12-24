import os
import json
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import AsyncMock, Mock, patch

from retriever_eval.database import QuestionDB
from retriever_eval.generation_eval import evaluate_generation, context_for, v2_context, generate, score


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

    @patch.dict(os.environ, OPENAI_API_KEY="offline", BEDROCK_KEY="offline")
    @patch("retriever_eval.generation_eval.generate", return_value="One [1]")
    def test_factual_score_reuses_answer_and_invalidates_changed_reference(self, generate):
        self.case['reference'] = 'One.'
        calls = []
        async def fake_score(question, result, save, faithfulness, relevancy, factual, reference, reference_hash):
            calls.append(reference)
            result['scores'].update(faithfulness=1.0, relevancy=0.8, factual_correctness=0.7)
            result['factual_reference_hash'] = reference_hash
            save()
        with patch('retriever_eval.generation_eval.score', side_effect=fake_score):
            first = evaluate_generation(self.case, 'gold', self.search, None, online=True)
            self.assertEqual(first['scores']['factual_correctness'], 0.7)
            evaluate_generation(self.case, 'gold', self.search, None, online=True)
            self.case['reference'] = 'A changed answer.'
            offline = evaluate_generation(self.case, 'gold', self.search, None)
            self.assertNotIn('factual_correctness', offline['scores'])
            self.assertEqual(offline['scores']['faithfulness'], 1.0)
            evaluate_generation(self.case, 'gold', self.search, None, online=True)
        self.assertEqual(calls, ['One.', 'A changed answer.'])
        generate.assert_called_once()

    @patch.dict(os.environ, OPENAI_API_KEY="offline", BEDROCK_KEY="offline")
    def test_factual_judge_receives_response_and_reference(self):
        result = {'judge': 'judge', 'answer': 'One.', 'passages': [],
                  'scores': {'faithfulness': 1.0, 'relevancy': 1.0}}
        evaluator = Mock()
        evaluator.ascore = AsyncMock(return_value=Mock(value=0.75))
        factory = Mock(return_value=evaluator)
        with patch('ragas.llms.llm_factory', return_value=Mock()):
            asyncio.run(score('Question?', result, Mock(), Mock(), Mock(), factory, 'Reference.', 'hash'))
        evaluator.ascore.assert_awaited_once_with(response='One.', reference='Reference.')
        self.assertEqual(result['scores']['factual_correctness'], 0.75)
        self.assertEqual(result['factual_reference_hash'], 'hash')

    @patch("embedding.providers.invoke_bedrock")
    @patch("boto3.Session")
    def test_claude_receives_grounded_prompt(self, session, invoke):
        from retrieval.context import BuiltContext, ContextSource
        context = BuiltContext("[1] One.", (ContextSource("[1]", "p", "doc", (1,)),))
        invoke.return_value = {"content": [{"type": "text", "text": "One [1]"}], "stop_reason": "end_turn"}
        self.assertEqual(generate("How many?", context, "eu.anthropic.claude-sonnet-4-6"), "One [1]")
        payload = invoke.call_args.args[2]
        self.assertIn("only the supplied context", payload["system"])
        self.assertIn("[1] One.", payload["messages"][0]["content"])
        self.assertIn("How many?", payload["messages"][0]["content"])
        invoke.return_value["stop_reason"] = "max_tokens"
        with self.assertRaisesRegex(ValueError, "обрезан"):
            generate("How many?", context, "eu.anthropic.claude-sonnet-4-6")

    @patch("langchain_openai.ChatOpenAI")
    @patch.dict(os.environ, BEDROCK_KEY="offline", BEDROCK_REGION="eu-north-1")
    def test_luna_uses_bedrock(self, chat):
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda
        from retrieval.context import BuiltContext, ContextSource
        context = BuiltContext("[1] One.", (ContextSource("[1]", "p", "doc", (1,)),))
        chat.return_value = RunnableLambda(lambda prompt: AIMessage(content="One [1]"))
        self.assertEqual(generate("How many?", context, "global.openai.gpt-6-luna"), "One [1]")
        self.assertEqual(chat.call_args.kwargs["base_url"],
                         "https://bedrock-runtime.eu-north-1.amazonaws.com/openai/v1")
        self.assertEqual(chat.call_args.kwargs["api_key"], "offline")

    @patch("langchain_openai.ChatOpenAI")
    def test_luna_receives_grounded_prompt(self, chat):
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda
        from retrieval.context import BuiltContext, ContextSource
        context = BuiltContext("[1] One.", (ContextSource("[1]", "p", "doc", (1,)),))
        prompts = []
        chat.return_value = RunnableLambda(lambda prompt: prompts.append(prompt) or AIMessage(content="One [1]"))
        self.assertEqual(generate("How many?", context, "gpt-6-luna"), "One [1]")
        self.assertEqual(chat.call_args.kwargs['model'], 'gpt-6-luna')
        messages = prompts[0].to_messages()
        self.assertIn("only the supplied context", messages[0].content)
        self.assertIn("[1] One.", messages[1].content)
        self.assertIn("How many?", messages[1].content)

    @patch("retriever_eval.generation_eval.route_batch", return_value={"routes": {"q": "general"}})
    def test_context(self, route):
        rank = Mock()
        rank.rank.return_value = [{"chunk": dict(id="x", embedding_text="Two.",
                                  metadata={"source": "doc", "pages": [2]})}]
        context, passages, _ = context_for(self.case, "retrieved", self.search, rank)
        self.assertEqual(context.text, "[1] Two.")
        self.assertEqual(passages[0]["text"], "Two.")
        self.assertEqual(self.search.call_args.kwargs["limit"], 20)

    @patch("retriever_eval.ragas_quality.snapshot_fingerprint", return_value="snapshot")
    @patch("retriever_eval.ragas_quality.retrieval_config", return_value=[])
    def test_v2_uses_saved_merged_top10_and_rejects_mismatch(self, config, fingerprint):
        from retriever_eval.decomposition import rrf_merge
        hits = [{"chunk": {"id": str(i), "embedding_text": f"Passage {i}",
                           "metadata": {"source": "doc", "pages": [1]}}} for i in range(12)]
        trace = {"pipeline": "decomposed", "branches": [{"final": hits}]}
        contexts = [h["chunk"]["embedding_text"] for h in rrf_merge([hits], limit=12, rrf_k=1)]
        with self.search.database.connect() as db:
            db.execute("CREATE TABLE ragas_retrieval_snapshots (question_id TEXT, fingerprint TEXT, payload TEXT)")
            db.execute("CREATE TABLE ragas_retrieval_traces (id INTEGER PRIMARY KEY, question_id TEXT, fingerprint TEXT, payload TEXT)")
            db.execute("INSERT INTO ragas_retrieval_snapshots VALUES (?,?,?)", ("q", "snapshot", json.dumps(contexts)))
            db.execute("INSERT INTO ragas_retrieval_traces (question_id,fingerprint,payload) VALUES (?,?,?)", ("q", "snapshot", json.dumps(trace)))
        context, passages, _ = v2_context(self.case, self.search, "paragraph", "bge")
        self.assertEqual(len(passages), 10)
        self.assertIn("Passage 9", context.text)
        self.assertNotIn("Passage 10", context.text)
        result = evaluate_generation(self.case, "v2", self.search, None)
        self.assertEqual(result["passages"], passages)
        self.assertNotIn("answer", result)
        result5 = evaluate_generation(self.case, "v2", self.search, None, k=5)
        self.assertEqual(len(result5["passages"]), 5)
        with patch.dict(os.environ, OPENAI_API_KEY="offline", BEDROCK_KEY="offline"), \
             patch("retriever_eval.generation_eval.generate", side_effect=["Five", "Ten"]), \
             patch("retriever_eval.generation_eval.score", new_callable=AsyncMock):
            self.assertEqual(evaluate_generation(self.case, "v2", self.search, None, k=5, online=True)["answer"], "Five")
            self.assertEqual(evaluate_generation(self.case, "v2", self.search, None, k=10, online=True)["answer"], "Ten")
        self.assertEqual(evaluate_generation(self.case, "v2", self.search, None, k=5)["answer"], "Five")
        self.assertEqual(evaluate_generation(self.case, "v2", self.search, None, k=10)["answer"], "Ten")
        with self.search.database.connect() as db:
            db.execute("UPDATE ragas_retrieval_snapshots SET payload=?", (json.dumps(["mismatch"]),))
        self.assertIn("не совпадает", evaluate_generation(self.case, "v2", self.search, None)["error"])

    @patch.dict(os.environ, OPENAI_API_KEY="offline", BEDROCK_KEY="offline", RAGAS_DO_NOT_TRACK="true",
                RAGAS_GENERATION_JUDGE_MODEL="global.openai.gpt-6-luna")
    @patch("retriever_eval.generation_eval.generate", return_value="One [1]")
    def test_ragas_with_local_responses(self, generate):
        from ragas.llms import llm_factory
        from openai import AsyncOpenAI
        llm = llm_factory("gpt-4.1-mini", client=AsyncOpenAI(api_key="offline"))

        async def predict(prompt, schema):
            if schema.__name__ == "StatementGeneratorOutput":
                return schema(statements=["One."])
            if schema.__name__ == "NLIStatementOutput":
                return schema(statements=[dict(statement="One.", reason="Direct", verdict=1)])
            return schema(question="How many?", noncommittal=0)

        provider = Mock()
        provider.embed_query.return_value = [1., 0.]
        provider.embed_queries.return_value = [[1., 0.]] * 3
        with patch("ragas.llms.llm_factory", return_value=llm), \
             patch.object(llm, "agenerate", side_effect=predict), \
             patch("retriever_eval.relevancy_embeddings.create_embeddings", return_value=provider):
            result = evaluate_generation(self.case, "gold", self.search, None, online=True)
            self.assertNotIn("error", result)
            self.assertEqual(result["scores"], {"faithfulness": 1., "relevancy": 1.})
            self.assertEqual(result, evaluate_generation(self.case, "gold", self.search, None))
            self.assertNotIn("answer", evaluate_generation(self.case, "retrieved", self.search, None))
            generate.assert_called_once()
