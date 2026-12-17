from tempfile import TemporaryDirectory
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import os
from retriever_eval.database import QuestionDB
from retriever_eval.router import classify, route_batch, RouterError


class RouterTests(TestCase):
    @patch("openai.OpenAI")
    def test_only_text_and_positions_sent(self, api):
        client = api.return_value.__enter__.return_value
        create = client.chat.completions.create
        response = create.return_value.choices.__getitem__.return_value.message
        response.content = '{"1":"general","0":"tariff"}'
        self.assertEqual(classify(["Tarif?", "Как войти?"], "model"), ["tariff", "general"])
        self.assertEqual(create.call_args.kwargs["messages"][1]["content"], '{"0": "Tarif?", "1": "Как войти?"}')
        response.content = '{"0":"unknown"}'
        with self.assertRaises(RouterError):
            classify(["test"], "model")

    @patch.dict(os.environ, OPENAI_ROUTER_MODEL="model")
    @patch("retriever_eval.router.classify", return_value=["general"])
    def test_cache_and_model_change(self, predict):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "questions.sqlite3"
            db = QuestionDB(path)
            with db.connect() as conn:
                conn.executemany("INSERT INTO questions VALUES (?,?,?)", [("a", "Q", "{}"), ("b", "B", "{}")])
            route_batch(db, {"a": "Q"})
            result = route_batch(QuestionDB(path), {"a": "Q", "b": "B"})
            self.assertEqual(result["cached"], 1)
            predict.assert_called_with(["B"], "model")
            os.environ["OPENAI_ROUTER_MODEL"] = "other"
            route_batch(db, {"a": "Q"})
            predict.assert_called_with(["Q"], "other")
