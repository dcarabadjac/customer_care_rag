"""Evaluate the production answer prompt on reference or retrieved passages."""
import asyncio
from hashlib import sha256
import json
import math
import os
import re
import sqlite3
from threading import Lock
from types import SimpleNamespace

from retrieval.context import build_context
from .judge import judge_key
from .generation_judge import generation_judge_llm, is_claude
from .factual_judge import VERSION as FACTUAL_JUDGE_VERSION, judge_facts
from .relevancy_judge import VERSION as RELEVANCY_JUDGE_VERSION, judge_relevancy
from .generation_models import generator_model as resolve_generator_model, selected_judge, alternative_judges
from embedding.providers import COHERE_MODEL
from .router import route_batch

LOCK = Lock()


def invalid_citations(answer, passages):
    labels = {p["label"] for p in passages}
    return list(dict.fromkeys(label for label in re.findall(r"\[[0-9]+\]", answer) if label not in labels))
FACTUAL_MODES = {
    "factual_correctness": "f1",
    "factual_precision": "precision",
    "factual_recall": "recall",
}
EMBEDDING = COHERE_MODEL
GENERATION_MODEL = "global.openai.gpt-6-luna"


def provider_error_detail(exc):
    """Expose service status without logging credentials or request contents."""
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    code = ""
    message = ""
    if response is not None and hasattr(response, "json"):
        code = getattr(response, "headers", {}).get("x-amzn-errortype", "")
        try:
            body = response.json()
            code = body.get("__type") or body.get("code") or code
            message = body.get("message") or body.get("Message") or ""
        except (ValueError, AttributeError):
            pass
    if not status and not code:
        return ""
    code = str(code).split("#")[-1].split(":")[0]
    code = code if code.replace("_", "").isalnum() and len(code) <= 80 else ""
    detail = " ".join(str(part) for part in (status, code) if part)
    if "aws_review" in str(message).lower() or "data retention" in str(message).lower():
        detail += " · проверьте Bedrock Data Retention"
    return detail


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


def context_for(case, source, search, reranker, strategy="paragraph"):
    question, key = case["question"], case["id"]
    route = None
    if source == "gold":
        if not case.get("expected_chunks", {}).get(strategy):
            raise ValueError("Для выбранного чанкинга нет эталонных чанков.")
        chunks = [SimpleNamespace(id=c["id"], embedding_text=c["text"],
                  metadata={"source": case["expected_document"], "pages": c["pages"]})
                  for c in case["expected_chunks"][strategy]]
    else:
        route = route_batch(search.database, {key: question})["routes"][key]
        hits = search(question, "paragraph", "hybrid_stanza_llm", question_id=key,
                      limit=20 if route == "general" else 5, rrf_k=1)
        if route == "general":
            hits = reranker.rank(question, hits, 5)
        chunks = [SimpleNamespace(**h["chunk"]) for h in hits[:5]]
    context = build_context([SimpleNamespace(chunk=c) for c in chunks], max_chars=None if source == "gold" else 8000)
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
            raise ValueError("Нет сохранённой выдачи decomposed для выбранных настроек.")
        row = conn.execute("""SELECT s.payload, t.payload FROM ragas_retrieval_snapshots s
            JOIN ragas_retrieval_traces t ON t.question_id=s.question_id AND t.fingerprint=s.fingerprint
            WHERE s.question_id=? AND s.fingerprint=? ORDER BY t.id DESC LIMIT 1""",
            (case["id"], fingerprint)).fetchone()
    if not row:
        raise ValueError("Нет сохранённой выдачи decomposed для выбранных настроек.")
    contexts, trace = map(json.loads, row)
    hits = _trace_hits(trace, contexts)
    if hits is None:
        raise ValueError("Сохранённая выдача не совпадает с историей поиска decomposed.")
    chunks = [SimpleNamespace(**hit["chunk"]) for hit in hits[:k]]
    context = build_context([SimpleNamespace(chunk=c) for c in chunks], max_chars=None)
    texts = {c.id: c.embedding_text for c in chunks}
    passages = [dict(label=s.label, id=s.chunk_id, source=s.source, pages=list(s.pages),
                     text=texts[s.chunk_id]) for s in context.sources]
    if not passages:
        raise ValueError("Нет чанков, помещающихся в контекст генерации.")
    return context, passages, fingerprint


CLAUDE_ANSWER_INSTRUCTIONS = (
    "Answer the specific question directly and concisely. Cover every requested "
    "part, including relevant thresholds, exceptions and conditions. Include "
    "additional details only when needed to answer the question or avoid a "
    "misleading answer. Avoid repeating conclusions, broad background and "
    "unrelated recommendations. If a requested fact is missing, state that briefly."
)
CLAUDE_ANSWER_PROMPT_VERSION = "claude-concise-v1"
CLAUDE_STRICT_PROMPT_VERSION = "claude-strict-v1"
LUNA_STRICT_PROMPT_VERSION = "luna-strict-v1"
CLAUDE_STRICT_INSTRUCTIONS = (
    "Identify the specific subquestions in the user's request and answer each directly "
    "using the supplied context. Include conditions and exceptions only when they "
    "materially change the answer to the specific question. Do not expand into related "
    "topics, general product information, fees, eligibility, contacts or procedures "
    "unless requested or necessary for a correct answer. Do not comment on missing "
    "context unless it prevents answering a requested part of the question. "
    "Stop once all requested parts have been answered."
)


def generate(question, context, model, aws_region=None, *, system_instructions=None):
    from generation import generate_answer
    if ".openai." in model:
        from langchain_openai import ChatOpenAI
        key = os.getenv("BEDROCK_KEY", "").strip()
        if not key:
            raise ValueError("Укажите BEDROCK_KEY.")
        region = os.getenv("BEDROCK_REGION") or "eu-north-1"
        options = {"reasoning_effort": "none"} if model.endswith("gpt-6-luna") else {}
        llm = ChatOpenAI(model=model, api_key=key,
                         base_url=f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1",
                         timeout=120, max_retries=1, **options)
        return generate_answer(question, context, llm, system_instructions=system_instructions or "").text
    if not model.startswith(("anthropic.", "eu.anthropic.", "us.anthropic.", "global.anthropic.")):
        from langchain_openai import ChatOpenAI
        return generate_answer(question, context, ChatOpenAI(model=model, timeout=60, max_retries=1),
                               system_instructions=system_instructions or "").text
    from embedding.providers import BedrockRuntime, DEFAULT_AWS_REGION, invoke_bedrock
    from langchain_core.runnables import RunnableLambda

    client = BedrockRuntime(os.getenv("BEDROCK_REGION") or aws_region or DEFAULT_AWS_REGION)

    def invoke(prompt):
        messages = prompt.to_messages()
        response = invoke_bedrock(client, model, {
            "anthropic_version": "bedrock-2023-05-31", "max_tokens": 8192 if "opus-5-6" in model else 2048,
            "system": messages[0].content,
            "messages": [{"role": "user", "content": messages[1].content}],
        })
        if response.get("stop_reason") == "max_tokens":
            raise ValueError("Ответ Claude обрезан по лимиту токенов.")
        text = "".join(part.get("text", "") for part in response.get("content", []) if part.get("type") == "text")
        if not text.strip():
            raise ValueError("Claude вернул пустой ответ.")
        return text

    return generate_answer(question, context, RunnableLambda(invoke),
                           system_instructions=(CLAUDE_ANSWER_INSTRUCTIONS if system_instructions is None
                                                else system_instructions)).text


def evaluate_generation(case, source, search, reranker, *, online=False, generate_only=False, strategy="paragraph", reranker_name="bge", k=10, base_reference=False, generator_model=None, judge_model=None, prompt_variant="standard", retriever_config=None):
    if source not in ("gold", "retrieved", "v2"):
        raise ValueError("Invalid context source")
    model = resolve_generator_model(generator_model)
    if prompt_variant not in ("standard", "strict"):
        raise ValueError("Неизвестный вариант промпта.")
    luna = model.endswith("gpt-6-luna")
    if prompt_variant == "strict" and not (is_claude(model) or luna):
        raise ValueError("Строгий промпт доступен только для Claude и GPT-6 Luna.")
    aws_region = getattr(search, "aws_region", None)
    if not isinstance(aws_region, str) or not aws_region:
        aws_region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION")
    judge = selected_judge(judge_model)
    reference = reference_for(case, base=base_reference)
    reference_hash = sha256(reference.encode()).hexdigest() if reference else None
    v2 = None
    if source == "v2":
        from .ragas_quality import CHUNK_STRATEGIES
        allowed_rerankers = ("bge", "cohere") if retriever_config is None else ("bge", "cohere", "amazon", "qwen", "llm")
        if strategy not in CHUNK_STRATEGIES or reranker_name not in allowed_rerankers or type(k) is not int or k not in (5, 10):
            raise ValueError("Некорректные настройки ретривера")
        try:
            if retriever_config is None:
                v2 = v2_context(case, search, strategy, reranker_name, k)
            else:
                from .retriever_config import snapshot
                fp, hits = snapshot(case, search, reranker, retriever_config, online=online)
                if hits is None:
                    raise ValueError("Нет сохранённой выдачи Retriever для выбранных настроек.")
                context = build_context([SimpleNamespace(chunk=SimpleNamespace(
                    id=h["chunk"]["id"], embedding_text=h["chunk"]["embedding_text"],
                    metadata=h["chunk"]["metadata"])) for h in hits], max_chars=None)
                texts = {h["chunk"]["id"]: h["chunk"]["embedding_text"] for h in hits}
                passages = [dict(label=s.label, id=s.chunk_id, source=s.source, pages=list(s.pages),
                                 text=texts[s.chunk_id]) for s in context.sources]
                v2 = context, passages, fp
        except ValueError as exc:
            return dict(model=model, judge=judge, scores={}, error=str(exc))
        except Exception as exc:
            detail = provider_error_detail(exc) or type(exc).__name__
            return dict(model=model, judge=judge, scores={}, error=f"Ошибка Retriever · {detail}.")
    if source == "gold" and not case.get("expected_chunks", {}).get(strategy):
        return dict(model=model, judge=judge, scores={}, error="Для выбранного чанкинга нет эталонных чанков.")
    signature = [1, source, case["question"], model, judge, EMBEDDING, 1536, "search_query", "ragas-0.4.4",
                 case["expected_chunks"][strategy] if source == "gold" else
                 ([strategy, reranker_name, v2[2], v2[1], f"top{k}-unlimited-v2"] if source == "v2" else
                  [search.collections["paragraph"], search.embedding_model, search.dimensions,
                   search.qdrant_url, os.getenv("OPENAI_ROUTER_MODEL")])]
    if source == "gold":
        signature.append("all-reference-chunks-v1")
        if strategy != "paragraph":
            signature.append(strategy)
    if ".openai." in model:
        aws_region = os.getenv("BEDROCK_REGION") or "eu-north-1"
    signature.extend([aws_region or "eu-north-1", os.getenv("BEDROCK_REGION") or "eu-north-1"])
    if is_claude(model):
        signature.append(CLAUDE_ANSWER_PROMPT_VERSION)
        if prompt_variant == "strict":
            signature.append(CLAUDE_STRICT_PROMPT_VERSION)
    elif luna and prompt_variant == "strict":
        signature.append(LUNA_STRICT_PROMPT_VERSION)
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
            for old_judge in alternative_judges(judge) if not row else ():
                old_signature = signature.copy()
                old_signature[4] = old_judge
                old_fingerprint = sha256(json.dumps(old_signature, sort_keys=True).encode()).hexdigest()
                previous = conn.execute("SELECT result FROM generation_eval WHERE question_id=? AND fingerprint=?",
                                        (case["id"], old_fingerprint)).fetchone()
                if previous and json.loads(previous[0]).get("answer"):
                    break
                previous = None
        result = json.loads(row[0]) if row else dict(model=model, judge=judge, scores={})
        if prompt_variant == "strict":
            result["prompt_variant"] = "strict"
        if previous:
            old = json.loads(previous[0])
            for field in ("answer", "passages", "route"):
                if field in old:
                    result[field] = old[field]
        if (result.get("factual_reference_hash") != reference_hash or not reference
                or result.get("factual_judge_version") != FACTUAL_JUDGE_VERSION):
            for name in FACTUAL_MODES:
                result["scores"].pop(name, None)
            result.pop("factual_reference_hash", None)
            result.pop("factual_judge_version", None)
            result.pop("factual_judgment", None)
        if result.get("relevancy_judge_version") != RELEVANCY_JUDGE_VERSION:
            result["scores"].pop("relevancy", None)
            result.pop("relevancy_judgment", None)
        required = {"faithfulness", "relevancy"} | (set(FACTUAL_MODES) if reference else set())
        if not online or (generate_only and result.get("answer")) or (not generate_only and required <= result["scores"].keys()):
            if not row and source == "gold":
                result["passages"] = context_for(case, source, search, reranker, strategy)[1]
            if not row and source == "v2":
                result["passages"] = v2[1]
            return result
        stage = "Подготовка RAGAS"
        try:
            if "answer" not in result:
                stage = "Получение контекста"
                context, passages, route = (v2[0], v2[1], "decomposed") if source == "v2" else context_for(case, source, search, reranker, strategy)
                result.update(passages=passages, route=route)
                if not passages:
                    return dict(result, error="Нет чанков для генерации.")
                stage = "Генерация ответа"
                if prompt_variant == "strict":
                    result["answer"] = generate(case["question"], context, model, aws_region,
                                                system_instructions=CLAUDE_STRICT_INSTRUCTIONS)
                else:
                    result["answer"] = generate(case["question"], context, model, aws_region)
                result["invalid_citations"] = invalid_citations(result["answer"], passages)
                save()
            if generate_only:
                return result
            stage = "Оценка судьи"
            if not judge_key("global.openai.gpt-6-luna" if is_claude(judge) else judge):
                return dict(result, error="Не задан ключ для судьи RAGAS.")
            os.environ["RAGAS_DO_NOT_TRACK"] = "true"
            from ragas.metrics.collections import Faithfulness
            asyncio.run(score(case["question"], result, save, Faithfulness,
                              reference, reference_hash))
        except Exception as exc:
            if type(exc).__name__ == "IncompleteOutputException":
                return dict(result, error=f"{stage} — ответ судьи обрезан. Увеличьте RAGAS_JUDGE_MAX_TOKENS и повторите оценку.")
            if isinstance(exc, ValueError):
                message = str(exc)
                if message.startswith("Unknown citation: ") and message.removeprefix("Unknown citation: ").strip("[]").isdigit():
                    label = message.removeprefix("Unknown citation: ")
                    return dict(result, error=f"{stage} — модель сослалась на отсутствующий чанк {label}. Повторите генерацию.")
                if message in ("Укажите BEDROCK_KEY.", "Ответ Claude обрезан по лимиту токенов.",
                               "Claude вернул пустой ответ."):
                    return dict(result, error=f"{stage} — {message}")
            detail = provider_error_detail(exc)
            if detail:
                return dict(result, error=f"{stage} — {type(exc).__name__} · {detail}.")
            return dict(result, error=f"{stage} — {type(exc).__name__}. Проверьте настройки и доступность моделей.")
        return result


async def score(question, result, save, faithfulness, reference, reference_hash):
    async with generation_judge_llm(result["judge"]) as llm:
        metrics = {
            "faithfulness": (faithfulness(llm=llm), {"retrieved_contexts": [
                p["text"] for p in result["passages"]]}),
        }
        for name, (metric, extra) in metrics.items():
            if name in result["scores"]:
                continue
            output = await metric.ascore(user_input=question, response=result["answer"], **extra)
            value = float(output.value)
            result["scores"][name] = value if math.isfinite(value) else None
            save()
        if (result.get("relevancy_judge_version") != RELEVANCY_JUDGE_VERSION
                or "relevancy" not in result["scores"]):
            judgment = await judge_relevancy(llm, question, result["answer"])
            result["scores"]["relevancy"] = judgment["score"]
            result["relevancy_judgment"] = judgment
            result["relevancy_judge_version"] = RELEVANCY_JUDGE_VERSION
            save()
        if reference and not set(FACTUAL_MODES) <= result["scores"].keys():
            judgment = await judge_facts(llm, question, result["answer"], reference, result["passages"])
            result["scores"].update(factual_correctness=judgment["f1"],
                                    factual_precision=judgment["precision"],
                                    factual_recall=judgment["recall"])
            result["factual_reference_hash"] = reference_hash
            result["factual_judge_version"] = FACTUAL_JUDGE_VERSION
            result["factual_judgment"] = judgment
            save()
