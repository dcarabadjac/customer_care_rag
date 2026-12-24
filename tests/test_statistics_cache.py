from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from retriever_eval.database import QuestionDB
from retriever_eval.statistics import StatisticsCache


class StatisticsTests(TestCase):
    def test_trace_is_saved_with_metrics_and_required_for_reuse(self):
        with TemporaryDirectory() as folder:
            db = QuestionDB(Path(folder) / "questions.sqlite3")
            cache = StatisticsCache(db, {"a": {"question": "q"}})
            key = cache.key("local", "col", "paragraph", "semantic", "model", 1536, None)
            cache.save(key, "a", {"hit": True})
            self.assertEqual(cache.read(key, require_trace=True)[0], {})
            cache.save(key, "a", {"hit": True}, {"final": [{"chunk": {"id": "x"}}]})
            self.assertEqual(cache.read(key, require_trace=True)[0], {"a": {"hit": True}})
            with db.connect() as conn:
                self.assertEqual(conn.execute("SELECT count(*) FROM search_statistics_traces").fetchone()[0], 1)
            cache.save(key, "a", {"hit": False})
            self.assertEqual(cache.read(key, require_trace=True)[0], {})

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
