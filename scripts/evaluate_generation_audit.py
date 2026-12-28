"""Evaluate the saved audit answers with RAGAS. Sends data to configured providers."""
import argparse
import asyncio
import csv
import json
import math
import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv


async def evaluate(rows, database, destination):
    from ragas.metrics.collections import (
        AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, Faithfulness,
    )
    from retriever_eval.generation_judge import generation_judge_llm
    from retriever_eval.judge import judge_model
    from retriever_eval.relevancy_embeddings import BedrockRelevancyEmbeddings

    saved = json.loads(destination.read_text()) if destination.exists() else {}
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        async with generation_judge_llm(judge_model()) as llm:
            metrics = {
                "ragas_context_precision": ContextPrecisionWithReference(llm=llm),
                "ragas_context_recall": ContextRecall(llm=llm),
                "ragas_faithfulness": Faithfulness(llm=llm),
                "ragas_answer_relevancy": AnswerRelevancy(
                    llm=llm, embeddings=BedrockRelevancyEmbeddings()),
            }
            for row in rows:
                q = row["question_id"]
                candidates = [json.loads(r[0]) for r in db.execute(
                    "SELECT result FROM generation_eval WHERE question_id=?", (q,))]
                matches = [r for r in candidates if r.get("answer") == row["answer"]
                           and len(r.get("passages", [])) == int(row["top_k"])]
                if not matches:
                    raise ValueError(f"No matching saved answer for {q}")
                contexts = [p["text"] for p in matches[-1]["passages"]]
                args = {
                    "ragas_context_precision": dict(user_input=row["question"], reference=row["reference"], retrieved_contexts=contexts),
                    "ragas_context_recall": dict(user_input=row["question"], reference=row["reference"], retrieved_contexts=contexts),
                    "ragas_faithfulness": dict(user_input=row["question"], response=row["answer"], retrieved_contexts=contexts),
                    "ragas_answer_relevancy": dict(user_input=row["question"], response=row["answer"]),
                }
                values = saved.setdefault(q, {})
                for name, metric in metrics.items():
                    if name in values:
                        continue
                    value = float((await metric.ascore(**args[name])).value)
                    if not math.isfinite(value):
                        raise ValueError(f"Nonfinite {name} for {q}")
                    values[name] = value
                    destination.write_text(json.dumps(saved, ensure_ascii=False, indent=2))
                print(q, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Allow paid external evaluation")
    parser.add_argument("--audit", type=Path, default=Path("artifacts/generation_audit/metrics.csv"))
    parser.add_argument("--database", type=Path, default=Path("data/multi_evidence_pilot_ro.sqlite3"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/generation_audit/ragas_scores.json"))
    args = parser.parse_args()
    if not args.execute:
        parser.error("External evaluation requires --execute")
    load_dotenv(".env")
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    with args.audit.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    asyncio.run(evaluate(rows, args.database, args.output))


if __name__ == "__main__":
    main()
