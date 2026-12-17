from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from retriever_eval.database import QuestionDB
from retriever_eval.statistics import StatisticsCache


class StatisticsTests(TestCase):
    def test_resume_and_reuse(self):
        with TemporaryDirectory() as folder:
            db = QuestionDB(Path(folder) / "questions.sqlite3")
            cases = {"a": {"question": "q"}, "b": {"question": "other"}}
            cache = StatisticsCache(db, cases)
            args = ("local", "collection", "paragraph", "hybrid", "model", 1536)
            key = cache.key(*args, 1)
            self.assertEqual(cache.read(key), ({}, "sqlite"))
            cache.save(key, "a", {"hit": True})
            with patch.object(db, "connect", side_effect=AssertionError):
                self.assertEqual(cache.read(key), ({"a": {"hit": True}}, "memory"))
            restarted = StatisticsCache(db, cases)
            self.assertEqual(restarted.read(key), ({"a": {"hit": True}}, "sqlite"))
            restarted.save(key, "a", {"hit": False})
            restarted.save(key, "b", {"hit": True})
            self.assertEqual(restarted.read(key)[0], {"a": {"hit": False}, "b": {"hit": True}})
            self.assertEqual(restarted.read(cache.key(*args, 60))[0], {})
            changed = StatisticsCache(db, {"a": {"question": "changed"}})
            self.assertEqual(changed.read(changed.key(*args, 1))[0], {})
