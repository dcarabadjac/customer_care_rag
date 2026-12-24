import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from retriever_eval.__main__ import grade
from retriever_eval.database import QuestionDB
from retriever_eval.decomposition import balanced_merge, grade_parts, plan_batch, rank_parts, rrf_merge, validate_plan
from retriever_eval.noise import evaluate
from retriever_eval.router import RouterError
from retriever_eval.statistics import StatisticsCache


def hits(*ids):
    return [{"chunk": {"id": key, "metadata": {"source": "other"}}} for key in ids]


class SplitTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = QuestionDB(Path(tmp.name) / "db")
        with self.db.connect() as conn:
            conn.execute("INSERT INTO questions VALUES ('q','raw','{}')")
        self.cases = {"q": {"question": "raw", "expected_document": "doc",
                           "evidence": ["a", "b"], "expected_chunks": {"paragraph": [
                               {"id": "a", "evidence_ids": [1]}, {"id": "b", "evidence_ids": [2]}]}}}
        self.rows = {"q": {"noisy": "neon блок и цена перевыпуска", "clean": "hidden clean text"}}
        self.search = Mock(database=self.db, collections={"paragraph": "col"}, qdrant_url="test",
                           embedding_model="model", dimensions=1536)
        self.rank = Mock()
        self.plan = {"question": "Как заблокировать Neon и сколько стоит перевыпуск?",
                     "subqueries": [{"question": "Как заблокировать Neon?", "route": "general"},
                                    {"question": "Стоимость перевыпуска Neon?", "route": "tariff"}]}

    def evaluate(self, mode, offline=False):
        return evaluate(self.cases, self.rows, ["q"], mode, self.search,
                        StatisticsCache(self.db, self.cases), self.rank, grade, cache_only=offline)

    @patch("openai.OpenAI")
    def test_mixed_routes_and_cache(self, api):
        self.assertEqual(self.evaluate("corrected_split", True), {})
        api.assert_not_called()
        call = api.return_value.__enter__.return_value.chat.completions.create
        call.return_value.choices[0].message.content = json.dumps({"0": self.plan})
        self.search.side_effect = [hits("z", "a"), hits("a", "b")]
        self.rank.rank.return_value = hits("a", "z")
        result = self.evaluate("corrected_split")
        self.assertTrue(result["q"]["metrics"]["complete"])
        self.assertEqual(json.loads(call.call_args.kwargs["messages"][1]["content"]), {"0": self.rows["q"]["noisy"]})
        self.assertEqual([c.kwargs["limit"] for c in self.search.call_args_list], [20, 10])
        self.assertTrue(all(c.kwargs["bm25_preprocessing"] == "experimental" for c in self.search.call_args_list))
        with self.db.connect() as conn:
            settings = json.loads(conn.execute("SELECT settings FROM search_statistics").fetchone()[0])
        self.assertEqual(settings["merge"], "rrf-v1-k1")
        self.assertIn("bm25_expansion", settings)
        self.assertEqual([c.args[0] for c in self.search.call_args_list],
                         [p["question"] for p in self.plan["subqueries"]])
        self.rank.rank.assert_called_once_with("Как заблокировать Neon?", hits("z", "a"), 10)
        self.assertEqual(result, self.evaluate("corrected_split", True))
        self.assertEqual(result, self.evaluate("corrected_split"))
        self.assertEqual(self.evaluate("split", True), {})
        call.assert_called_once()
        self.search.prefetch_embeddings.assert_called_once()

    @patch("retriever_eval.decomposition.structured_response")
    def test_simple_raw(self, predict):
        predict.return_value = {"0": {"question": "changed", "subqueries": [
            {"question": "rewritten", "route": "tariff"}]}}
        self.search.return_value = hits("a")
        result = self.evaluate("split")["q"]
        self.assertEqual(result["question"], self.rows["q"]["noisy"])
        self.assertEqual(result["subqueries"][0]["question"], self.rows["q"]["noisy"])
        self.rank.rank.assert_not_called()
        self.assertFalse(result["metrics"]["complete"])

    def test_independent_top_five(self):
        rankings = [hits("a", "u", "v", "w", "x"), hits("y", "z", "j", "k", "b")]
        scores = grade_parts(self.cases["q"], "paragraph", rankings, grade)
        self.assertFalse(scores["complete"])
        self.assertTrue(scores["complete_per_subquery"])
        self.assertEqual(scores["branch_evidence"], [[1], [2]])
        rankings[1].insert(0, hits("n")[0])
        self.assertFalse(grade_parts(self.cases["q"], "paragraph", rankings, grade)["complete_per_subquery"])

    def test_balanced_merge(self):
        result = balanced_merge([hits("a", "b", "x", "c"), hits("a", "d", "c"), [], hits("d", "e")])
        self.assertEqual([h["chunk"]["id"] for h in result], ["a", "d", "e", "b", "c", "x"])
        self.assertEqual(len(balanced_merge([hits(*range(20))])), 10)

    def test_rrf_merge_rewards_occurrence_in_multiple_branches(self):
        merged = rrf_merge([hits('a', 'shared', 'shared'), hits('b', 'shared')], rrf_k=1)
        self.assertEqual([h['chunk']['id'] for h in merged], ['shared', 'a', 'b'])
        self.assertAlmostEqual(merged[0]['merge_rrf_score'], 2 / 3)
        self.assertEqual(merged[0]['branch_ranks'], {'1': 2, '2': 2})
        self.assertEqual([h['chunk']['id'] for h in rrf_merge([hits('x', 'y')], limit=1)], ['x'])

    @patch("retriever_eval.decomposition.structured_response")
    def test_romanian_plan_and_per_intent_retrieval(self, predict):
        original = "Сколько стоит обслуживание Gold и Neon?"
        plan = {"question": "Cât costă administrarea Gold și Neon?", "subqueries": [
            {"question": "Cât costă administrarea Gold?", "route": "tariff"},
            {"question": "Cum funcționează Neon?", "route": "general"}]}
        predict.return_value = {"0": plan}
        result = plan_batch(self.db, {"q": original}, normalize=True, cache_only=False, romanian=True)["q"]
        self.assertEqual(result, plan)
        self.assertIn("Translate the entire", predict.call_args.args[2])
        self.search.side_effect = [hits("a", "b", "c"), hits("d", "e", "f", "g")]
        self.rank.rank.return_value = hits("f", "d", "e")
        ranked = rank_parts(result["subqueries"], self.search, "q", self.rank, 3, bm25_preprocessing="experimental")
        self.assertEqual([[h['chunk']['id'] for h in row] for row in ranked], [['a', 'b', 'c'], ['f', 'd', 'e']])
        self.assertEqual([call.kwargs['limit'] for call in self.search.call_args_list], [3, 20])
        self.assertTrue(all(call.kwargs['bm25_preprocessing'] == 'experimental' for call in self.search.call_args_list))
        self.rank.rank.assert_called_once_with('Cum funcționează Neon?', hits('d', 'e', 'f', 'g'), 3)

    @patch("retriever_eval.decomposition.structured_response")
    def test_coordinated_questions_keep_three_distinct_intents(self, predict):
        original = ("În aplicația bancară, setarea numărului SMS activează OTP, "
                    "schimbarea lui modifică numărul OTP și cum se actualizează?")
        parts = [
            {"question": "Setarea numărului SMS în aplicația bancară activează SMS OTP?", "route": "general"},
            {"question": "Schimbarea numărului SMS în aplicația bancară modifică numărul OTP?", "route": "general"},
            {"question": "Cum se actualizează numărul OTP pentru aplicația bancară?", "route": "general"},
        ]
        predict.return_value = {"0": {"question": original, "subqueries": parts}}
        result = plan_batch(self.db, {"q": original}, normalize=True, cache_only=False, romanian=True)["q"]
        self.assertEqual(result["subqueries"], parts)
        prompt = predict.call_args.args[2]
        self.assertIn("several coordinated clauses", prompt)
        self.assertIn("do not invent new questions", prompt)

    def test_per_intent_search_uses_selected_chunk_strategy(self):
        self.search.return_value = hits('a')
        rank_parts([{'question': 'q', 'route': 'tariff'}], self.search, 'q', self.rank, 3,
                   strategy='section_with_parent', rrf_k=37)
        self.assertEqual(self.search.call_args.args[1], 'section_with_parent')
        self.assertEqual(self.search.call_args.kwargs['rrf_k'], 37)

    def test_single_named_product_is_preserved_in_each_subquery(self):
        original = 'Google Pay: câte tranzacții sunt vizibile și cum sunt afișate?'
        plan = {'question': original, 'subqueries': [
            {'question': 'Câte tranzacții sunt vizibile în aplicație?', 'route': 'general'},
            {'question': 'Cum sunt afișate tranzacțiile Google Pay?', 'route': 'general'}]}
        result = validate_plan(original, plan, True)
        self.assertEqual(result['subqueries'][0]['question'], 'Google Pay · Câte tranzacții sunt vizibile în aplicație?')
        self.assertEqual(result['subqueries'][1]['question'], 'Cum sunt afișate tranzacțiile Google Pay?')

    def test_multiple_named_products_are_not_assigned_to_other_subqueries(self):
        original = 'Compară Apple Pay și Google Pay'
        plan = {'question': original, 'subqueries': [
            {'question': 'Cum funcționează Apple Pay?', 'route': 'general'},
            {'question': 'Cum funcționează Google Pay?', 'route': 'general'}]}
        result = validate_plan(original, plan, True)
        self.assertEqual(result['subqueries'][0]['question'], 'Cum funcționează Apple Pay?')
        self.assertEqual(result['subqueries'][1]['question'], 'Cum funcționează Google Pay?')

    def test_reranker_modes_preserve_requested_behavior(self):
        parts = [{'question': 'general', 'route': 'general'}, {'question': 'tariff', 'route': 'tariff'}]
        self.search.return_value = hits('a')
        self.rank.rank.return_value = hits('a')
        for mode, kind, expected in [('off', 'text', 0), ('on', 'text', 2),
                                     ('llm', 'text', 1), ('oracle', 'tariff', 0),
                                     ('oracle', 'text', 2)]:
            with self.subTest(mode=mode, kind=kind):
                self.rank.rank.reset_mock()
                rank_parts(parts, self.search, 'q', self.rank, 10, rerank_mode=mode, oracle_kind=kind)
                self.assertEqual(self.rank.rank.call_count, expected)

    @patch("retriever_eval.decomposition.structured_response")
    def test_invalid_output_is_not_saved(self, predict):
        predict.return_value = {"0": self.plan}
        with self.assertRaises(RouterError):
            plan_batch(self.db, {"q": "Neon 50 EUR"}, normalize=True, cache_only=False)
        self.assertEqual(plan_batch(self.db, {"q": "Neon 50 EUR"}, normalize=True, cache_only=True), {})
        for parts in ([], self.plan["subqueries"] * 2, [{"question": "x", "route": "other"}]):
            with self.assertRaises(ValueError):
                validate_plan("x", {"question": "x", "subqueries": parts}, False)

    def test_service_heading_preserved_without_treating_it_as_money(self):
        for service in ["3ds", "3D Secure", "3дс", "P2P"]:
            plan = {"question": "Памятка клиенту", "subqueries": [
                {"question": "Как нельзя хранить пароль?", "route": "general"},
                {"question": "Что делать с подозрительной SMS?", "route": "general"}]}
            result = validate_plan(service + " памятка клиенту", plan, True)
            for part in result["subqueries"]:
                self.assertTrue(part["question"].startswith("P2P" if service == "P2P" else "3DS"))
        with self.assertRaisesRegex(ValueError, "пропущено 3"):
            validate_plan("3DS 3 EUR", {"question": "3DS EUR", "subqueries": [{}]}, True)

    @patch("retriever_eval.decomposition.structured_response")
    def test_one_invalid_plan_does_not_block_batch(self, predict):
        with self.db.connect() as conn:
            conn.execute("INSERT INTO questions VALUES ('bad','50 EUR','{}')")
        self.rows["bad"] = {"noisy": "50 EUR"}
        self.cases["bad"] = self.cases["q"]
        predict.return_value = {"0": self.plan, "1": self.plan}
        self.search.return_value = hits("a", "b")
        self.rank.rank.return_value = hits("a")
        result = evaluate(self.cases, self.rows, ["q", "bad"], "corrected_split", self.search,
                          StatisticsCache(self.db, self.cases), self.rank, grade)
        self.assertTrue(result["q"]["metrics"]["complete"])
        self.assertIn("50", result["bad"]["error"])
        self.assertNotIn("metrics", result["bad"])

    def test_grouped_context_reuses_citations(self):
        from retrieval.context import grouped_context
        def passage(key):
            return {"chunk": {"id": key, "embedding_text": key,
                              "metadata": {"source": "doc", "pages": [1]}}}
        groups = [[passage("a"), passage("b")], [passage("a"), passage("c")]]
        context = grouped_context(self.plan["subqueries"], groups, max_chars=6)
        self.assertEqual([s.chunk_id for s in context.sources], ["a", "c"])
        self.assertIn("See [1]", context.text)
        self.assertIn("[2] c", context.text)

    def test_grouped_context_can_include_six_per_part(self):
        from retrieval.context import grouped_context
        group = [{"chunk": {"id": str(i), "embedding_text": str(i),
                            "metadata": {"source": "doc", "pages": [1]}}} for i in range(6)]
        context = grouped_context([{"question": "q"}], [group], max_chunks_per_part=6)
        self.assertEqual(len(context.sources), 6)
