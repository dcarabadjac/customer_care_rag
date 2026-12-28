"""Inspect factual correctness on a cached answer without generating a new one."""
import asyncio
from hashlib import sha256
import json

from .generation_eval import evaluate_generation, reference_for
from .generation_judge import generation_judge_llm
from .generation_models import BEDROCK_MODELS
from .factual_judge import VERSION, judge_facts

TRACE_JUDGES = BEDROCK_MODELS


async def run_trace(answer, reference, judge, question="", passages=()):
    async with generation_judge_llm(judge) as llm:
        result = {"judge": judge, "steps": []}
        try:
            judgment = await judge_facts(llm, question, answer, reference, passages)
            result["score"] = judgment["f1"]
            result["steps"].append({"schema": "Direct factual judgment", "output": judgment})
        except Exception as exc:
            result["error"] = type(exc).__name__
        return result


def factual_trace(case, source, search, reranker, *, judge, online=False, strategy="paragraph",
                  reranker_name="bge", k=10, base_reference=False, generator_model=None, judge_model=None,
                  prompt_variant="standard", retriever_config=None):
    if judge not in TRACE_JUDGES:
        raise ValueError("Неизвестный судья.")
    cached = evaluate_generation(case, source, search, reranker, online=False, strategy=strategy,
                                 reranker_name=reranker_name, k=k, base_reference=base_reference,
                                 generator_model=generator_model, judge_model=judge_model, prompt_variant=prompt_variant,
                                 retriever_config=retriever_config)
    answer = cached.get("answer")
    reference = reference_for(case, base=base_reference)
    if not answer or not reference:
        return {"error": cached.get("error") or "Нет сохранённого ответа или референса."}
    passages = cached.get("passages", [])
    fingerprint = sha256(json.dumps([VERSION, case["question"], answer, reference, passages, judge],
                                    ensure_ascii=False).encode()).hexdigest()
    with search.database.connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS generation_factual_traces (
            question_id TEXT, fingerprint TEXT, payload TEXT NOT NULL,
            PRIMARY KEY(question_id, fingerprint))""")
        row = conn.execute("SELECT payload FROM generation_factual_traces WHERE question_id=? AND fingerprint=?",
                           (case["id"], fingerprint)).fetchone()
    if row:
        saved = json.loads(row[0])
        if not online or "error" not in saved:
            return saved
    if not online:
        return {"error": "Трасса ещё не сохранена.", "judge": judge}
    result = asyncio.run(run_trace(answer, reference, judge, case["question"], passages))
    with search.database.connect() as conn:
        conn.execute("INSERT OR REPLACE INTO generation_factual_traces VALUES (?,?,?)",
                     (case["id"], fingerprint, json.dumps(result, ensure_ascii=False, allow_nan=False)))
    return result
