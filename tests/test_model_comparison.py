import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from retriever_eval.model_comparison import JUDGE, METRICS, SERIES, VERSION, compare_models


class ModelComparisonTest(TestCase):
    def test_only_aligned_questions_are_averaged(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.sqlite3"
            with sqlite3.connect(path) as db:
                db.execute("CREATE TABLE generation_eval (question_id TEXT, result TEXT)")
                for index, (_, model, k) in enumerate(SERIES):
                    for q in ("aligned", "mismatch"):
                        ids = list(range(k))
                        if q == "mismatch" and index == 2:
                            ids[0] = 99
                        result = dict(model=model, judge=JUDGE, factual_judge_version=VERSION,
                                      passages=[dict(id=i) for i in ids],
                                      scores={name: 0.5 for name in METRICS})
                        db.execute("INSERT INTO generation_eval VALUES (?,?)", (q, json.dumps(result)))
            result = compare_models(path)
            self.assertEqual(result["count"], 1)
            self.assertEqual(len(result["series"]), len(SERIES))
            self.assertEqual(result["series"][0]["scores"]["faithfulness"], 0.5)
