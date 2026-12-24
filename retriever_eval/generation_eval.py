"""Evaluate the production answer prompt on reference or retrieved passages."""
import asyncio
from hashlib import sha256
import json
import math
import os
import sqlite3
from threading import Lock
from types import SimpleNamespace

from retrieval.context import build_context
from .judge import judge_model, judge_key
from .generation_judge import generation_judge_model, generation_judge_llm, is_claude
from embedding.providers import COHERE_MODEL
from .router import route_batch

LOCK = Lock()
EMBEDDING = COHERE_MODEL
GENERATION_MODEL = "global.openai.gpt-6-luna"


def reference_for(case, *, base=False):
    reference = case.get("reference")
    if isinstance(reference, str) and reference.strip():
        return reference
    if base:
        from .ragas_quality import DB
        if DB.is_file():
            with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as conn:
                row = conn.execute("SELECT reference FROM quality_labels WHERE id=?", (case["id"],)).fetchone()
            if row and isinstance(row[0], str) and row[0].strip():
                return row[0]
    return None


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


def v2_context(case, search, strategy, reranker_name, k=10):
    """Use the exact saved RAGAS retrieval snapshot, without paid search calls."""
    from .ragas_quality import retrieval_config, snapshot_fingerprint, _trace_hits
    config = retrieval_config(search, reranker_name, "decomposed", strategy)
    fingerprint = snapshot_fingerprint(case["question"], config, "experimental")
    with search.database.connect() as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"ragas_retrieval_snapshots", "ragas_retrieval_traces"} <= tables:
            raise ValueError("Нет сохранённой выдачи pipeline v2 для выбранных настроек.")
        row = conn.execute("""SELECT s.payload, t.payload FROM ragas_retrieval_snapshots s
            JOIN ragas_retrieval_traces t ON t.question_id=s.question_id AND t.fingerprint=s.fingerprint
            WHERE s.question_id=? AND s.fingerprint=? ORDER BY t.id DESC LIMIT 1""",
            (case["id"], fingerprint)).fetchone()
    if not row:
        raise ValueError("Нет сохранённой выдачи pipeline v2 для выбранных настроек.")
    contexts, trace = map(json.loads, row)
    hits = _trace_hits(trace, contexts)
    if hits is None:
        raise ValueError("Сохранённая выдача не совпадает с историей поиска pipeline v2.")
    chunks = [SimpleNamespace(**hit["chunk"]) for hit in hits[:k]]
    context = build_context([SimpleNamespace(chunk=c) for c in chunks], max_chars=8000)
    texts = {c.id: c.embedding_text for c in chunks}
    passages = [dict(label=s.label, id=s.chunk_id, source=s.source, pages=list(s.pages),
                     text=texts[s.chunk_id]) for s in context.sources]
    if not passages:
        raise ValueError("Нет чанков, помещающихся в контекст генерации.")
    return context, passages, fingerprint


def generate(question, context, model, aws_region=None):
    from generation import generate_answer
    if ".openai." in model:
        from langchain_openai import ChatOpenAI
        key = os.getenv("BEDROCK_KEY") or os.getenv("AWS_BEARER_TOKEN_BEDROCK")
        if not key:
            raise ValueError("Укажите BEDROCK_KEY или AWS_BEARER_TOKEN_BEDROCK.")
        region = os.getenv("BEDROCK_REGION") or "eu-north-1"
        llm = ChatOpenAI(model=model, api_key=key,
                         base_url=f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1",
                         reasoning_effort="none", timeout=120, max_retries=1)
        return generate_answer(question, context, llm).text
    if not model.startswith(("anthropic.", "eu.anthropic.", "us.anthropic.", "global.anthropic.")):
        from langchain_openai import ChatOpenAI
        return generate_answer(question, context, ChatOpenAI(model=model, timeout=60, max_retries=1)).text
    import boto3
    from botocore.config import Config
    from embedding.providers import DEFAULT_AWS_REGION, invoke_bedrock
    from langchain_core.runnables import RunnableLambda

    client = boto3.Session().client("bedrock-runtime", region_name=aws_region or DEFAULT_AWS_REGION,
                                    config=Config(connect_timeout=5, read_timeout=120, retries={"mode": "standard", "total_max_attempts": 3}))

    def invoke(prompt):
        messages = prompt.to_messages()
        response = invoke_bedrock(client, model, {
            "anthropic_version": "bedrock-2023-05-31", "max_tokens": 2048,
            "system": messages[0].content,
            "messages": [{"role": "user", "content": messages[1].content}],
        })
        if response.get("stop_reason") == "max_tokens":
            raise ValueError("Ответ Claude обрезан по лимиту токенов.")
        text = "".join(part.get("text", "") for part in response.get("content", []) if part.get("type") == "text")
        if not text.strip():
            raise ValueError("Claude вернул пустой ответ.")
        return text

    return generate_answer(question, context, RunnableLambda(invoke)).text


def evaluate_generation(case, source, search, reranker, *, online=False, strategy="paragraph", reranker_name="bge", k=10, base_reference=False):
    if source not in ("gold", "retrieved", "v2"):
        raise ValueError("Invalid context source")
    model = os.getenv("GENERATION_BEDROCK_MODEL") or os.getenv("GENERATION_OPENAI_MODEL") or GENERATION_MODEL
    aws_region = getattr(search, "aws_region", None)
    if not isinstance(aws_region, str) or not aws_region:
        aws_region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
    judge = generation_judge_model()
    reference = reference_for(case, base=base_reference)
    reference_hash = sha256(reference.encode()).hexdigest() if reference else None
    v2 = None
    if source == "v2":
        from .ragas_quality import CHUNK_STRATEGIES
        if strategy not in CHUNK_STRATEGIES or reranker_name not in ("bge", "cohere") or type(k) is not int or k not in (5, 10):
            raise ValueError("Некорректные настройки ретривера")
        try:
            v2 = v2_context(case, search, strategy, reranker_name, k)
        except ValueError as exc:
            return dict(model=model, judge=judge, scores={}, error=str(exc))
    signature = [1, source, case["question"], model, judge, EMBEDDING, 1536, "search_query", "ragas-0.4.4",
                 case["expected_chunks"]["paragraph"] if source == "gold" else
                 ([strategy, reranker_name, v2[2], v2[1], f"top{k}-max8000-v1"] if source == "v2" else
                  [search.collections["paragraph"], search.embedding_model, search.dimensions,
                   search.qdrant_url, os.getenv("OPENAI_ROUTER_MODEL")])]
    if ".openai." in model:
        aws_region = os.getenv("BEDROCK_REGION") or "eu-north-1"
    signature.extend([aws_region or "eu-north-1", os.getenv("BEDROCK_REGION") or "eu-north-1"])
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
            previous = None
            if not row and judge != judge_model():
                old_signature = signature.copy()
                old_signature[4] = judge_model()
                old_fingerprint = sha256(json.dumps(old_signature, sort_keys=True).encode()).hexdigest()
                previous = conn.execute("SELECT result FROM generation_eval WHERE question_id=? AND fingerprint=?",
                                        (case["id"], old_fingerprint)).fetchone()
        result = json.loads(row[0]) if row else dict(model=model, judge=judge, scores={})
        if previous:
            old = json.loads(previous[0])
            for field in ("answer", "passages", "route"):
                if field in old:
                    result[field] = old[field]
        if result.get("factual_reference_hash") != reference_hash or not reference:
            result["scores"].pop("factual_correctness", None)
            result.pop("factual_reference_hash", None)
        required = {"faithfulness", "relevancy"} | ({"factual_correctness"} if reference else set())
        if not online or required <= result["scores"].keys():
            if not row and source == "gold":
                result["passages"] = context_for(case, source, search, reranker)[1]
            if not row and source == "v2":
                result["passages"] = v2[1]
            return result
        stage = "Подготовка RAGAS"
        try:
            if not judge_key("global.openai.gpt-6-luna" if is_claude(judge) else judge):
                return dict(result, error="Не задан ключ для судьи RAGAS.")
            os.environ["RAGAS_DO_NOT_TRACK"] = "true"
            from ragas.metrics.collections import Faithfulness, AnswerRelevancy, FactualCorrectness
            if "answer" not in result:
                stage = "Получение контекста"
                context, passages, route = (v2[0], v2[1], "pipeline v2") if source == "v2" else context_for(case, source, search, reranker)
                result.update(passages=passages, route=route)
                if not passages:
                    return dict(result, error="Нет чанков для генерации.")
                stage = "Генерация ответа"
                result["answer"] = generate(case["question"], context, model, aws_region)
                save()
            stage = "Оценка RAGAS"
            asyncio.run(score(case["question"], result, save, Faithfulness, AnswerRelevancy,
                              FactualCorrectness, reference, reference_hash))
        except Exception as exc:
            if type(exc).__name__ == "IncompleteOutputException":
                return dict(result, error=f"{stage} — ответ судьи обрезан. Увеличьте RAGAS_JUDGE_MAX_TOKENS и повторите оценку.")
            return dict(result, error=f"{stage} — {type(exc).__name__}. Проверьте настройки и доступность моделей.")
        return result


async def score(question, result, save, faithfulness, relevancy, factual_correctness, reference, reference_hash):
    from .relevancy_embeddings import BedrockRelevancyEmbeddings

    async with generation_judge_llm(result["judge"]) as llm:
        metrics = {
            "faithfulness": (faithfulness(llm=llm), {"retrieved_contexts": [
                p["text"] for p in result["passages"]]}),
            "relevancy": (relevancy(llm=llm, embeddings=BedrockRelevancyEmbeddings()), {}),
        }
        for name, (metric, extra) in metrics.items():
            if name in result["scores"]:
                continue
            output = await metric.ascore(user_input=question, response=result["answer"], **extra)
            value = float(output.value)
            result["scores"][name] = value if math.isfinite(value) else None
            save()
        if reference and "factual_correctness" not in result["scores"]:
            output = await factual_correctness(llm=llm, mode="f1").ascore(response=result["answer"], reference=reference)
            value = float(output.value)
            result["scores"]["factual_correctness"] = value if math.isfinite(value) else None
            result["factual_reference_hash"] = reference_hash
            save()
