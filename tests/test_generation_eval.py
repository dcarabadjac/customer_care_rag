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

    def test_gold_uses_all_reference_chunks_without_search_or_truncation(self):
        self.case["expected_chunks"]["paragraph"] = [
            dict(id="a", text="A" * 9000, pages=[1]),
            dict(id="b", text="Second reference passage", pages=[2]),
        ]
        context, passages, route = context_for(self.case, "gold", self.search, None)
        self.assertEqual([p["id"] for p in passages], ["a", "b"])
        self.assertIn("A" * 9000, context.text)
        self.assertIsNone(route)
        self.search.assert_not_called()

    def test_gold_chunking_is_selected_and_cached_separately(self):
        self.case["expected_chunks"]["semantic_080"] = [dict(id="s", text="Semantic", pages=[2])]
        result = evaluate_generation(self.case, "gold", self.search, None, strategy="semantic_080")
        self.assertEqual([p["id"] for p in result["passages"]], ["s"])
        missing = evaluate_generation(self.case, "gold", self.search, None, strategy="sliding_window")
        self.assertIn("нет эталонных чанков", missing["error"])

    @patch("retriever_eval.database._semantic_records")
    def test_semantic_gold_matches_document_pages_and_evidence(self, records):
        from retriever_eval.database import _add_semantic
        records.return_value = {"doc": [
            ({"id": "s", "embedding_text": "fact", "metadata": {"pages": [2]}}, {2}, "fact"),
            ({"id": "other", "embedding_text": "fact", "metadata": {"pages": [3]}}, {3}, "fact"),
        ]}
        case = dict(expected_chunks={}, expected_document="doc", expected_pages=[2], evidence=["fact"])
        _add_semantic({"q": case}, "semantic")
        self.assertEqual([c["id"] for c in case["expected_chunks"]["semantic"]], ["s"])
        self.assertEqual(case["expected_chunks"]["semantic"][0]["evidence_ids"], [1])

    @patch("retriever_eval.generation_eval.generate", side_effect=ValueError("Unknown citation: [9]"))
    def test_unknown_citation_is_reported(self, generate):
        result = evaluate_generation(self.case, "gold", self.search, None, online=True)
        self.assertIn("отсутствующий чанк [9]", result["error"])

    @patch("retriever_eval.generation_eval.generate", return_value="One [2]")
    def test_invalid_citation_is_saved_as_warning(self, generate):
        result = evaluate_generation(self.case, "gold", self.search, None, online=True, generate_only=True)
        self.assertEqual(result["answer"], "One [2]")
        self.assertEqual(result["invalid_citations"], ["[2]"])
        cached = evaluate_generation(self.case, "gold", self.search, None, generate_only=True)
        self.assertEqual(cached["answer"], result["answer"])

    @patch("retriever_eval.generation_eval.generate", return_value="One [1]")
    @patch("retriever_eval.generation_eval.judge_key")
    def test_generate_only_saves_without_judge_or_metrics(self, judge_key, generate):
        with patch("retriever_eval.generation_eval.score", new_callable=AsyncMock) as scoring:
            result = evaluate_generation(self.case, "gold", self.search, None,
                                         online=True, generate_only=True)
            self.assertEqual(result["answer"], "One [1]")
            self.assertEqual(result["scores"], {})
            self.assertTrue(result["passages"])
            judge_key.assert_not_called()
            scoring.assert_not_awaited()
            cached = evaluate_generation(self.case, "gold", self.search, None)
            self.assertEqual(cached["answer"], result["answer"])
            judge_key.return_value = "configured"
            evaluate_generation(self.case, "gold", self.search, None, online=True)
            scoring.assert_awaited_once()
            generate.assert_called_once()

    def test_provider_error_detail_hides_raw_message(self):
        from requests import Response, HTTPError
        from retriever_eval.generation_eval import provider_error_detail
        response = Response()
        response.status_code = 403
        response.headers["x-amzn-errortype"] = "AccessDeniedException"
        response._content = b'{"message":"data retention requires aws_review; private text"}'
        detail = provider_error_detail(HTTPError(response=response))
        self.assertIn("403 AccessDeniedException", detail)
        self.assertIn("Data Retention", detail)
        self.assertNotIn("private text", detail)

    @patch.dict(os.environ, BEDROCK_KEY="offline")
    @patch("retriever_eval.generation_eval.generate", return_value="One [1]")
    def test_switching_judge_reuses_answer(self, generate):
        async def fake_score(question, result, save, *args):
            result["scores"].update(faithfulness=1., relevancy=1.)
            save()
        luna = "global.openai.gpt-6-luna"
        sonnet = "eu.anthropic.claude-sonnet-4-6"
        with patch("retriever_eval.generation_eval.score", side_effect=fake_score):
            first = evaluate_generation(self.case, "gold", self.search, None, online=True,
                                        generator_model=luna, judge_model=luna)
            second = evaluate_generation(self.case, "gold", self.search, None, online=True,
                                         generator_model=luna, judge_model=sonnet)
        self.assertEqual(first["answer"], second["answer"])
        self.assertEqual(second["judge"], sonnet)
        generate.assert_called_once()

    def test_rejects_unknown_models(self):
        with self.assertRaises(ValueError):
            evaluate_generation(self.case, "gold", self.search, None, generator_model="unknown")
        with self.assertRaises(ValueError):
            evaluate_generation(self.case, "gold", self.search, None, judge_model="unknown")

    @patch("retriever_eval.generation_eval.generate", return_value="One [1]")
    def test_claude_prompt_variants_have_separate_cache(self, generate):
        from retriever_eval.generation_eval import CLAUDE_STRICT_INSTRUCTIONS
        model = "eu.anthropic.claude-sonnet-4-6"
        options = dict(generator_model=model, online=True, generate_only=True)
        standard = evaluate_generation(self.case, "gold", self.search, None, **options)
        strict = evaluate_generation(self.case, "gold", self.search, None, prompt_variant="strict", **options)
        cached = evaluate_generation(self.case, "gold", self.search, None, generator_model=model,
                                     prompt_variant="strict")
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(generate.call_args.kwargs["system_instructions"], CLAUDE_STRICT_INSTRUCTIONS)
        self.assertNotIn("prompt_variant", standard)
        self.assertEqual(strict["prompt_variant"], "strict")
        self.assertEqual(cached["answer"], strict["answer"])
        with self.assertRaisesRegex(ValueError, "только для Claude"):
            evaluate_generation(self.case, "gold", self.search, None,
                                generator_model="global.openai.gpt-6.3-astra", prompt_variant="strict")

    @patch("retriever_eval.generation_eval.generate", return_value="One [1]")
    def test_luna_strict_prompt_has_separate_cache(self, generate):
        from retriever_eval.generation_eval import CLAUDE_STRICT_INSTRUCTIONS
        model = "global.openai.gpt-6-luna"
        options = dict(generator_model=model, online=True, generate_only=True)
        evaluate_generation(self.case, "gold", self.search, None, **options)
        strict = evaluate_generation(self.case, "gold", self.search, None, prompt_variant="strict", **options)
        evaluate_generation(self.case, "gold", self.search, None, generator_model=model, prompt_variant="strict")
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(generate.call_args.kwargs["system_instructions"], CLAUDE_STRICT_INSTRUCTIONS)
        self.assertEqual(strict["prompt_variant"], "strict")

    def test_expensive_models_selectable(self):
        from retriever_eval.generation_models import generator_model, selected_judge
        for model in ("global.openai.gpt-6.3-astra", "global.anthropic.claude-opus-5-6"):
            self.assertEqual(generator_model(model), model)
            self.assertEqual(selected_judge(model), model)

    @patch.dict(os.environ, OPENAI_API_KEY="offline", BEDROCK_KEY="offline")
    @patch("retriever_eval.generation_eval.generate", return_value="One [1]")
    def test_factual_score_reuses_answer_and_invalidates_changed_reference(self, generate):
        self.case['reference'] = 'One.'
        calls = []
        async def fake_score(question, result, save, faithfulness, reference, reference_hash):
            calls.append(reference)
            result['scores'].update(faithfulness=1.0, relevancy=0.8, factual_correctness=0.7,
                                    factual_precision=0.6, factual_recall=0.9)
            result['factual_reference_hash'] = reference_hash
            result['factual_judge_version'] = 'direct-factual-v2'
            result['relevancy_judge_version'] = 'direct-relevancy-v2'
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
                  'scores': {'faithfulness': 1.0, 'relevancy': 1.0},
                  'relevancy_judge_version': 'direct-relevancy-v2'}
        judgment = dict(f1=0.75, precision=0.6, recall=1.0)
        with patch('ragas.llms.llm_factory', return_value=Mock()), \
             patch('retriever_eval.generation_eval.judge_facts', new_callable=AsyncMock,
                   return_value=judgment) as judge:
            asyncio.run(score('Question?', result, Mock(), Mock(), 'Reference.', 'hash'))
        judge.assert_awaited_once()
        self.assertEqual(judge.await_args.args[1:], ('Question?', 'One.', 'Reference.', []))
        self.assertEqual(result['scores']['factual_correctness'], 0.75)
        self.assertEqual(result['scores']['factual_precision'], 0.6)
        self.assertEqual(result['scores']['factual_recall'], 1.0)
        self.assertEqual(result['factual_reference_hash'], 'hash')

    @patch("embedding.providers.invoke_bedrock")
    def test_claude_receives_grounded_prompt(self, invoke):
        from retrieval.context import BuiltContext, ContextSource
        context = BuiltContext("[1] One.", (ContextSource("[1]", "p", "doc", (1,)),))
        invoke.return_value = {"content": [{"type": "text", "text": "One [1]"}], "stop_reason": "end_turn"}
        self.assertEqual(generate("How many?", context, "eu.anthropic.claude-sonnet-4-6"), "One [1]")
        payload = invoke.call_args.args[2]
        self.assertIn("only the supplied context", payload["system"])
        self.assertIn("Answer the specific question directly and concisely", payload["system"])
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
        hits = [{"chunk": {"id": str(i), "embedding_text": f"Passage {i}" + " x" * 500,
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
        self.assertGreater(len(context.text), 8000)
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
            if schema.__name__ == "RelevancyJudgment":
                return schema(parts=[dict(request="How many?", coverage="full", reason="Direct")],
                              digression="none", reason="Direct answer")
            raise AssertionError(schema.__name__)

        with patch("ragas.llms.llm_factory", return_value=llm), \
             patch.object(llm, "agenerate", side_effect=predict):
            result = evaluate_generation(self.case, "gold", self.search, None, online=True)
            self.assertNotIn("error", result)
            self.assertEqual(result["scores"], {"faithfulness": 1., "relevancy": 1.})
            self.assertEqual(result, evaluate_generation(self.case, "gold", self.search, None))
            self.assertNotIn("answer", evaluate_generation(self.case, "retrieved", self.search, None))
            generate.assert_called_once()
