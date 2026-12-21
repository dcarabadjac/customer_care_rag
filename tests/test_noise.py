import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from retriever_eval.database import QuestionDB
from retriever_eval.noise import dataset, evaluate
from retriever_eval.router import safe_correction, route_batch
from retriever_eval.statistics import StatisticsCache


class NoiseTests(TestCase):
    @skipUnless(Path("eval/retriever_questions.jsonl").is_file() and Path("eval/noisy_questions.jsonl").is_file(), "Local evaluation dataset required")
    def test_snapshot(self):
        cases = {r["id"]: r for r in map(json.loads, Path("eval/retriever_questions.jsonl").read_text().splitlines())}
        rows = dataset(cases)
        self.assertEqual(list(rows.values()), list(map(json.loads, Path("eval/noisy_questions.jsonl").read_text().splitlines())))
        for row in rows.values():
            self.assertNotEqual(row["clean"], row["noisy"])
            self.assertEqual(re.findall(r"\d+", row["clean"]), re.findall(r"\d+", row["noisy"]))

    def test_guard(self):
        for candidate in ("", "Снять 20 EUR?", "Снять 10 USD?"):
            self.assertEqual(safe_correction("Снять 10 EUR?", candidate), "Снять 10 EUR?")

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = QuestionDB(Path(tmp.name) / "db")
        with self.db.connect() as conn:
            conn.execute("INSERT INTO questions VALUES ('a','Q','{}')")

    @patch("openai.OpenAI")
    def test_combined_call(self, api):
        create = api.return_value.__enter__.return_value.chat.completions.create
        create.return_value.choices[0].message.content = '{"0":{"route":"general","question":"Как войти?"}}'
        result = route_batch(self.db, {"a": "kak voiti"}, normalize=True)
        self.assertEqual(result["questions"]["a"], "Как войти?")
        self.assertEqual(route_batch(self.db, {"a": "kak voiti"}, normalize=True)["cached"], 1)
        self.assertEqual(route_batch(self.db, {"a": "kak voiti"}, cache_only=True)["routes"], {})
        create.assert_called_once()

    @patch("retriever_eval.router.classify")
    def test_inputs_and_cache(self, classify):
        cases = {"a": {"question": "Как войти?"}}
        rows = {"a": {"clean": "Как войти?", "noisy": "kak voiti"}}
        search = Mock(database=self.db, collections={"paragraph": "test"}, qdrant_url="test",
                      embedding_model="model", dimensions=1536)
        grade = Mock(return_value={"hit": True})
        ranker = Mock()
        def run(mode, offline=False):
            return evaluate(cases, rows, ["a"], mode, search, StatisticsCache(self.db, cases),
                            ranker, grade, cache_only=offline)
        self.assertEqual(run("noisy", True), {})
        classify.assert_not_called()
        search.prepare_batch.assert_not_called()
        classify.side_effect = [["general"], ["tariff"], ['{"route":"general","question":"Как войти?"}']]
        run("clean")
        run("noisy")
        run("corrected")
        self.assertEqual(run("corrected", True)["a"]["question"], "Как войти?")
        self.assertEqual([c.args[0] for c in search.call_args_list], ["Как войти?", "kak voiti"])
        ranker.rank.assert_called_once()
        self.assertIs(grade.call_args.args[0], cases["a"])

    @skipUnless(Path("eval/retriever_questions.jsonl").is_file(), "Local evaluation dataset required")
    def test_romanian_scripts(self):
        from retriever_eval.noise import romanian_script
        self.assertEqual(romanian_script("Cât costă transferul?"), "Кыт костэ трансферул?")
        self.assertEqual(romanian_script("Cum pot bloca cardul?", True), "Кум пот bloca cardul?")
        cases = {r["id"]: r for r in map(json.loads, Path("eval/retriever_questions.jsonl").read_text().splitlines())}
        ro = {key for key, row in cases.items() if row["language"] == "ro" and not row.get("components")}
        full, mixed = (dataset(cases, name) for name in ("ro_cyrillic", "ro_mixed"))
        self.assertEqual(ro, set(full))
        self.assertEqual(ro, set(mixed))
        for key in ro:
            self.assertNotEqual(full[key]["noisy"], mixed[key]["noisy"])
            self.assertRegex(mixed[key]["noisy"], "[a-z]")
            for row in (full[key], mixed[key]):
                self.assertRegex(row["noisy"], "[а-я]")
                protected = r"\d+|\b[A-Z]{2,}\b"
                self.assertEqual(re.findall(protected, row["clean"]), re.findall(protected, row["noisy"]))

    def test_script_variants_share_source_without_overwriting_results(self):
        cases = {str(i): dict(question=f"Cum pot bloca cardul {i}?", language="ro",
                              kind="text", evidence=["one"]) for i in range(120)}
        rows = dataset(cases)
        extra = [r for r in rows.values() if "source_id" in r]
        self.assertEqual(len({r["source_id"] for r in extra}), 100)
        for label in ("RO Cyrillic", "RO Mixed Script"):
            self.assertEqual(sum(r["noise"] == label for r in extra), 50)
        source, alias = extra[0]["source_id"], extra[0]["id"]
        with patch("retriever_eval.noise._evaluate_sources") as run:
            run.side_effect = lambda cases, batch, *args, **kwargs: {source: batch[source]["noisy"]}
            result = evaluate(cases, rows, [source, alias], "noisy", None, None, None, None)
        self.assertEqual(result, {k: rows[k]["noisy"] for k in (source, alias)})
