"""Compare strict Claude generation with saved answers on identical contexts."""
import argparse
import asyncio
import json
import os
import sqlite3
import statistics
from pathlib import Path

from dotenv import load_dotenv

from retrieval.context import BuiltContext, ContextSource
from retriever_eval.generation_eval import CLAUDE_STRICT_INSTRUCTIONS, generate, score
from retriever_eval.factual_judge import VERSION as FACTUAL_VERSION
from retriever_eval.model_comparison import JUDGE, METRICS

MODEL = "global.anthropic.claude-opus-5-6"


def load_cases(path):
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
        questions = {q: (text, json.loads(meta)) for q, text, meta in
                     db.execute("SELECT id,question,metadata FROM questions")}
        cases = {}
        for q, raw in db.execute("SELECT question_id,result FROM generation_eval ORDER BY rowid"):
            r = json.loads(raw)
            if (r.get("model") == MODEL and r.get("judge") == JUDGE
                    and len(r.get("passages", [])) == 10
                    and r.get("factual_judge_version") == FACTUAL_VERSION
                    and all(isinstance(r.get("scores", {}).get(k), (int, float)) for k in METRICS)):
                question, meta = questions[q]
                cases[q] = (question, meta.get("reference"), r)
    return cases


async def run(cases, output, concurrency):
    saved = json.loads(output.read_text()) if output.exists() else {}
    semaphore = asyncio.Semaphore(concurrency)

    def persist():
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(saved, ensure_ascii=False, indent=2, allow_nan=False))
        temp.replace(output)

    async def one(q, question, reference, baseline):
        import hashlib
        from ragas.metrics.collections import Faithfulness

        fingerprint = hashlib.sha256(json.dumps(
            [question, reference, baseline, CLAUDE_STRICT_INSTRUCTIONS],
            sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        async with semaphore:
            result = saved.get(q)
            if not result or result.get("experiment_fingerprint") != fingerprint:
                result = dict(model=MODEL, judge=JUDGE, passages=baseline["passages"],
                              scores={}, experiment_fingerprint=fingerprint)
                saved[q] = result
            try:
                if "answer" not in result:
                    passages = result["passages"]
                    context = BuiltContext(
                        "\n\n".join(f'{p["label"]} {p["text"]}' for p in passages),
                        tuple(ContextSource(p["label"], p["id"], p["source"], tuple(p["pages"]))
                              for p in passages))
                    result["answer"] = await asyncio.to_thread(
                        generate, question, context, MODEL,
                        system_instructions=CLAUDE_STRICT_INSTRUCTIONS)
                    persist()
                await score(question, result, persist, Faithfulness,
                            reference, hashlib.sha256(reference.encode()).hexdigest() if reference else None)
                result.pop("error", None)
                persist()
                print(q, "done", flush=True)
            except Exception as exc:
                result["error"] = type(exc).__name__
                persist()
                print(q, type(exc).__name__, flush=True)

    await asyncio.gather(*(one(q, *case) for q, case in cases.items()))
    matched = [q for q in cases if all(isinstance(saved.get(q, {}).get("scores", {}).get(k),
                                                    (int, float)) for k in METRICS)]
    if matched:
        print("Matched:", len(matched))
        for k in METRICS:
            print(k, "baseline", round(statistics.mean(cases[q][2]["scores"][k] for q in matched), 4),
                  "strict", round(statistics.mean(saved[q]["scores"][k] for q in matched), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--database", type=Path, default=Path("data/multi_evidence_pilot_ro.sqlite3"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/generation_audit/claude_strict.json"))
    args = parser.parse_args()
    if not args.execute or args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use --execute and positive limits for external model calls")
    load_dotenv(".env")
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    cases = dict(sorted(load_cases(args.database).items())[:args.limit])
    if not cases:
        parser.error("No complete saved baseline cases")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(cases, args.output, args.concurrency))


if __name__ == "__main__":
    main()
