"""Evaluate the production answer prompt on reference or retrieved passages."""
import asyncio
from hashlib import sha256
import json
import math
import os
from threading import Lock
from types import SimpleNamespace

from retrieval.context import build_context
from .router import route_batch

LOCK = Lock()
EMBEDDING = "text-embedding-3-small"


def context_for(case, source, search, reranker):
    question, key = case["question"], case["id"]
    route = None
    if source == "gold":
        chunks = [SimpleNamespace(id=c["id"], embedding_text=c["text"],
                  metadata={"source": case["expected_document"], "pages": c["pages"]})
                  for c in case["expected_chunks"]["paragraph"]]
    else:
        route = route_batch(search.database, {key: question})["routes"][key]
        hits = search(question, "paragraph", "hybrid_stanza_llm", question_id=key,
                      limit=20 if route == "general" else 5, rrf_k=1)
        if route == "general":
            hits = reranker.rank(question, hits, 5)
        chunks = [SimpleNamespace(**h["chunk"]) for h in hits[:5]]
    context = build_context([SimpleNamespace(chunk=c) for c in chunks], max_chars=8000)
    texts = {c.id: c.embedding_text for c in chunks}
    passages = [dict(label=s.label, id=s.chunk_id, source=s.source, pages=list(s.pages),
                     text=texts[s.chunk_id]) for s in context.sources]
    return context, passages, route


def generate(question, context, model):
    from generation import generate_answer
    from langchain_openai import ChatOpenAI
    return generate_answer(question, context, ChatOpenAI(model=model, timeout=60, max_retries=1)).text


def evaluate_generation(case, source, search, reranker, *, online=False):
    if source not in ("gold", "retrieved"):
        raise ValueError("Invalid context source")
    model = os.getenv("OPENAI_CHAT_MODEL") or "gpt-4.1-mini"
    judge = os.getenv("RAGAS_JUDGE_MODEL") or "gpt-6-luna"
    signature = [1, source, case["question"], model, judge, EMBEDDING, "ragas-0.4.4",
                 case["expected_chunks"]["paragraph"] if source == "gold" else
                 [search.collections["paragraph"], search.embedding_model, search.dimensions,
                  search.qdrant_url, os.getenv("OPENAI_ROUTER_MODEL")]]
    fingerprint = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    db = search.database
    key = (case["id"], fingerprint)

    def save():
        with db.connect() as conn:
            conn.execute("INSERT OR REPLACE INTO generation_eval VALUES (?,?,?)",
                         (*key, json.dumps(result, ensure_ascii=False, allow_nan=False)))

    with LOCK:
        with db.connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS generation_eval (
                question_id TEXT, fingerprint TEXT, result TEXT NOT NULL,
                PRIMARY KEY(question_id, fingerprint))""")
            row = conn.execute("SELECT result FROM generation_eval WHERE question_id=? AND fingerprint=?", key).fetchone()
        result = json.loads(row[0]) if row else dict(model=model, judge=judge, scores={})
        if not online or len(result["scores"]) == 2:
            if not row and source == "gold":
                result["passages"] = context_for(case, source, search, reranker)[1]
            return result
        stage = "Подготовка RAGAS"
        try:
            if not os.getenv("OPENAI_API_KEY"):
                return dict(result, error="Не задан OPENAI_API_KEY.")
            os.environ["RAGAS_DO_NOT_TRACK"] = "true"
            from ragas.metrics.collections import Faithfulness, AnswerRelevancy
            if "answer" not in result:
                stage = "Получение контекста"
                context, passages, route = context_for(case, source, search, reranker)
                result.update(passages=passages, route=route)
                if not passages:
                    return dict(result, error="Нет чанков для генерации.")
                stage = "Генерация ответа"
                result["answer"] = generate(case["question"], context, model)
                save()
            stage = "Оценка RAGAS"
            asyncio.run(score(case["question"], result, save, Faithfulness, AnswerRelevancy))
        except Exception as exc:
            return dict(result, error=f"{stage} — {type(exc).__name__}. Проверьте настройки и доступность моделей.")
        return result


async def score(question, result, save, faithfulness, relevancy):
    from openai import AsyncOpenAI
    from ragas.embeddings.openai_provider import OpenAIEmbeddings
    from ragas.llms import llm_factory

    async with AsyncOpenAI(timeout=60, max_retries=1) as client:
        llm = llm_factory(result["judge"], client=client)
        metrics = {
            "faithfulness": (faithfulness(llm=llm), {"retrieved_contexts": [
                p["text"] for p in result["passages"]]}),
            "relevancy": (relevancy(llm=llm, embeddings=OpenAIEmbeddings(
                client=client, model=EMBEDDING)), {}),
        }
        for name, (metric, extra) in metrics.items():
            if name in result["scores"]:
                continue
            output = await metric.ascore(user_input=question, response=result["answer"], **extra)
            value = float(output.value)
            result["scores"][name] = value if math.isfinite(value) else None
            save()
