"""Recalculate saved factual judgments locally without calling any model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from retriever_eval.factual_judge import FactualJudgment, VERSION, calculate


def recalculate(path, execute, backup):
    count = 0
    from retriever_eval.ragas_quality import DB
    base_references = {}
    if DB.is_file():
        with sqlite3.connect(f"file:{DB.resolve()}?mode=ro", uri=True) as base:
            base_references = dict(base.execute("SELECT id,reference FROM quality_labels"))
    with sqlite3.connect(f"file:{path.resolve()}?mode={'rw' if execute else 'ro'}", uri=True) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='generation_eval'").fetchone():
            return 0
        rows = db.execute("""SELECT g.question_id,g.fingerprint,g.result,q.metadata
            FROM generation_eval g JOIN questions q ON q.id=g.question_id""")
        updates = []
        for q, fingerprint, raw, metadata in rows:
            result = json.loads(raw)
            if result.get("factual_judge_version") != "direct-factual-v1":
                continue
            reference = json.loads(metadata).get("reference")
            if not isinstance(reference, str) or not reference.strip():
                reference = base_references.get(q)
            if not isinstance(reference, str) or not reference.strip():
                continue
            if sha256(reference.encode()).hexdigest() != result.get("factual_reference_hash"):
                continue
            old = result.get("factual_judgment", {})
            if not old.get("judgment") or not result.get("answer"):
                continue
            judgment = FactualJudgment.model_validate(old["judgment"])
            updated = calculate(judgment, result["answer"], reference, result.get("passages", []))
            result["factual_judgment"] = updated
            result["factual_judge_version"] = VERSION
            result["scores"].update(factual_precision=updated["precision"],
                                    factual_recall=updated["recall"],
                                    factual_correctness=updated["f1"])
            updates.append((q, fingerprint, raw, json.dumps(result, ensure_ascii=False)))
        if execute and updates:
            with backup.open("a", encoding="utf-8") as out:
                for q, fingerprint, raw, _ in updates:
                    out.write(json.dumps(dict(database=str(path), question_id=q,
                                              fingerprint=fingerprint, result=json.loads(raw)),
                                         ensure_ascii=False) + "\n")
            db.executemany("UPDATE generation_eval SET result=? WHERE question_id=? AND fingerprint=?",
                           [(new, q, fp) for q, fp, _, new in updates])
        count = len(updates)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--backup", type=Path, default=Path("artifacts/generation_audit/factual_v1_backup.jsonl"))
    parser.add_argument("databases", nargs="*", type=Path, default=[
        Path("data/questions.sqlite3"), Path("data/multi_evidence_pilot.sqlite3"),
        Path("data/multi_evidence_pilot_ro.sqlite3"), Path("data/employee_questions.sqlite3")])
    args = parser.parse_args()
    if args.execute:
        args.backup.parent.mkdir(parents=True, exist_ok=True)
    for path in args.databases:
        if path.exists():
            print(path, recalculate(path, args.execute, args.backup))


if __name__ == "__main__":
    main()
