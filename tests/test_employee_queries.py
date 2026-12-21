import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from retriever_eval.__main__ import grade, normalize_evidence
from retriever_eval.database import QuestionDB
from retriever_eval.noise import dataset

SOURCE = Path("eval/employee_noisy.jsonl")


@skipUnless(SOURCE.is_file(), "Local employee benchmark required")
class EmployeeTests(TestCase):
    def test_pairs(self):
        with TemporaryDirectory() as tmp:
            cases = QuestionDB(Path(tmp) / "employee.db").load(SOURCE)
        pairs = dataset(cases)
        self.assertEqual(set(cases), set(pairs))
        self.assertEqual(len({row["noisy"] for row in pairs.values()}), len(cases))
        for key, case in cases.items():
            self.assertNotEqual(pairs[key]["clean"], pairs[key]["noisy"])
            self.assertEqual(pairs[key]["noisy"], case["question"])
            self.assertIn(len(case["evidence"]), (2, 3))
            for strategy, refs in case["expected_chunks"].items():
                hits = [{"chunk": c} for c in refs]
                self.assertTrue(grade(case, strategy, hits)["complete"])
                for i in range(len(hits)):
                    partial = grade(case, strategy, hits[:i] + hits[i+1:])
                    self.assertTrue(partial["hit"])
                    self.assertFalse(partial["complete"])

    @skipUnless(Path("parsed/chunks.jsonl").is_file(), "Local chunk exports required")
    def test_evidence_matches_real_chunks(self):
        cases = list(map(json.loads, SOURCE.read_text().splitlines()))
        for strategy in ("paragraph", "section", "section_with_parent", "sliding_window"):
            suffix = "" if strategy == "paragraph" else "-" + strategy
            chunks = {c["id"]: c for c in map(json.loads, Path(f"parsed/chunks{suffix}.jsonl").read_text().splitlines())}
            for r in cases:
                for c in r["expected_chunks"][strategy]:
                    actual = chunks[c["id"]]
                    self.assertEqual(actual["metadata"]["source"], r["expected_document"])
                    self.assertEqual(actual["embedding_text"], c["text"])
                    self.assertEqual(actual["metadata"]["pages"], c["pages"])
                    self.assertEqual(c["evidence_ids"], [i for i, f in enumerate(r["evidence"], 1)
                                     if normalize_evidence(f) in normalize_evidence(c["text"])])
