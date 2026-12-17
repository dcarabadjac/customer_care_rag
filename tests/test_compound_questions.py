import json
from unittest import TestCase, skipUnless

from retriever_eval.__main__ import grade, normalize_evidence
from retriever_eval.database import DEFAULT_SOURCE


class CompoundTests(TestCase):
    @skipUnless(DEFAULT_SOURCE.is_file() and (DEFAULT_SOURCE.parent / "archive" / "compound_401_412.jsonl").is_file(),
                "Local evaluation dataset and archived questions required")
    def test_required_evidence(self):
        cases = {row["id"]: row for row in map(json.loads, DEFAULT_SOURCE.read_text().splitlines())}
        archive = DEFAULT_SOURCE.parent / "archive" / "compound_401_412.jsonl"
        compound = list(map(json.loads, archive.read_text().splitlines()))
        self.assertEqual({r["expected_document"] for r in compound},
                         {r["expected_document"] for r in cases.values()})
        for case in compound:
            self.assertEqual(case["evidence"], [part for key in case["components"]
                                               for part in cases[key]["evidence"]])
            for strategy, chunks in case["expected_chunks"].items():
                self.assertEqual(len({c["id"] for c in chunks}), 2)
                self.assertCountEqual([c["evidence_ids"] for c in chunks], [[1], [2]])
                hits = [{"chunk": c} for c in chunks]
                for hit in hits:
                    c = hit["chunk"]
                    self.assertIn(normalize_evidence(case["evidence"][c["evidence_ids"][0]-1]),
                                  normalize_evidence(c["text"]))
                    partial = grade(case, strategy, [hit])
                    self.assertTrue(partial["hit"])
                    self.assertFalse(partial["complete"])
                self.assertTrue(grade(case, strategy, hits)["complete"])
