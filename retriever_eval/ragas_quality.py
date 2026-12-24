"""RAGAS evaluation of a saved retriever snapshot."""
import asyncio
from hashlib import sha256
import json
import math
import os
import sqlite3
from pathlib import Path
from functools import lru_cache

DB = Path("data/retriever_quality.sqlite3")
NAMES = ("context_precision", "context_recall", "context_entity_recall")
CHUNKS_PER_SUBQUESTION = 6
K_CHUNKS_PER_SUBQUESTION = 3
RETRIEVAL_PER_SUBQUESTION = 10
CHUNK_STRATEGIES = ("paragraph", "section", "section_with_parent", "sliding_window", "semantic", "semantic_080")


@lru_cache(maxsize=6)
def _chunk_records(strategy):
    suffix = {"paragraph": "", "section": "-section", "section_with_parent": "-section_with_parent", "sliding_window": "-sliding_window", "semantic": "-semantic", "semantic_080": "-semantic-080"}[strategy]
    with (Path("parsed") / f"chunks{suffix}.jsonl").open(encoding="utf-8") as stream:
        return {chunk["id"]: chunk for chunk in map(json.loads, stream) if chunk}


def _grade_retrieval(case, strategy, hits):
    if not case or not case.get("evidence") or not case.get("expected_chunks", {}).get(strategy) or hits is None:
        return None
    from .__main__ import grade
    metrics = grade(case, strategy, [dict(hit) for hit in hits[:10]])
    return {"complete_at_5": metrics["complete"], "hit_at_10": metrics["hit_at_10"],
            "complete_at_10": metrics["complete_at_10"]}


def _legacy_hits(payload, strategy):
    ids, texts = payload.get("retrieved_context_ids"), payload.get("retrieved_contexts")
    if not isinstance(ids, list) or not isinstance(texts, list) or len(ids) != len(texts):
        return None
    try:
        chunks = _chunk_records(strategy)
        selected = [chunks[cid] for cid in ids[:10]]
    except (OSError, KeyError, ValueError):
        return None
    if any(chunk["embedding_text"] != text for chunk, text in zip(selected, texts[:10])):
        return None
    return [{"chunk": chunk} for chunk in selected]


def _trace_hits(trace, contexts):
    if not trace:
        return None
    if trace.get("pipeline") == "decomposed":
        from .decomposition import rrf_merge
        if not isinstance(trace.get("branches"), list):
            return None
        hits = rrf_merge([branch["final"] for branch in trace["branches"]], limit=10, rrf_k=1)
    else:
        hits = trace.get("final")
    if hits is None or [hit["chunk"]["embedding_text"] for hit in hits[:10]] != contexts[:10]:
        return None
    return hits


def grouped_trace_contexts(plan, branches, limit):
    from .decomposition import rrf_merge
    rankings = [branch["final"][:limit] for branch in branches]
    merged = rrf_merge(rankings, limit=limit * len(rankings), rrf_k=1)
    return [hit["chunk"]["embedding_text"] for hit in merged]


def ranking_details(trace):
    """Join saved rankings by chunk ID, retaining candidates dropped by RRF."""
    rows = {}
    for stage in ("semantic", "bm25", "rrf", "final"):
        for position, hit in enumerate(trace.get(stage) or [], 1):
            chunk = hit.get("chunk") or {}
            chunk_id = chunk.get("id")
            if not chunk_id:
                continue
            row = rows.setdefault(chunk_id, {"id": chunk_id, "text": chunk.get("embedding_text", "")})
            row[stage + "_rank"] = position
            if stage in ("semantic", "rrf"):
                row[stage + "_score"] = hit.get("score")
            if stage == "final":
                row["rerank_score"] = hit.get("rerank_score")
    return sorted(rows.values(), key=lambda row: (row.get("final_rank", float("inf")),
                                                   row.get("rrf_rank", float("inf")),
                                                   row.get("semantic_rank", float("inf")),
                                                   row.get("bm25_rank", float("inf"))))


def list_questions(dataset="base", cases=None):
    if dataset == "multi":
        return [dict(id=k, question=c["question"], reference=c["reference"],
                     status=c.get("reference_status", "draft")) for k, c in sorted(cases.items())]
    if dataset != "base":
        raise ValueError("Неизвестный набор")

    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as conn:
        return [dict(id=key, question=json.loads(raw)["user_input"],
                     reference=reference, status=status)
                for key, raw, reference, status in conn.execute(
                    "SELECT s.id,s.payload,l.reference,l.status FROM snapshots s JOIN quality_labels l ON s.id=l.id ORDER BY s.id")]



def retrieval_config(search, reranker_name, pipeline, strategy="paragraph"):
    if strategy not in CHUNK_STRATEGIES or search is None or strategy not in search.collections:
        raise ValueError("Стратегия чанкинга недоступна для этого набора")
    config = [search.collections[strategy], search.embedding_model, search.dimensions,
              search.qdrant_url, "hybrid_stanza_llm", 1, "router-bge20", 1]
    if reranker_name == "cohere":
        config.append("cohere.rerank-v3-5:0:eu-central-1:v1")
    if reranker_name == "llm":
        from retrieval.reranker import LlmReranker
        config.append(LlmReranker().version)
    if reranker_name == "qwen":
        from retrieval.reranker import QwenReranker
        config.append(QwenReranker.version)
    if reranker_name == "amazon":
        from retrieval.reranker import AmazonReranker
        config.append(AmazonReranker.version)
    if pipeline in ("decomposed", "agentic", "agentic_hyde"):
        from .decomposition import _INSTRUCTIONS, _ROMANIAN
        from .router import router_model
        from retrieval.reranker import reranker_version
        config.extend(["romanian-decomposed-top10-rrf-v1", reranker_name,
                       reranker_version(reranker_name),
                       router_model(),
                       sha256((_INSTRUCTIONS + _ROMANIAN).encode()).hexdigest()])
    if pipeline in ("agentic", "agentic_hyde"):
        from .agentic import _PLAN_PROMPT, _PROMPT
        from .router import router_model
        config.extend(["agentic-rerank20-branch-top5-global-v8", router_model(),
                       sha256((_PLAN_PROMPT + _PROMPT).encode()).hexdigest()])
    if pipeline == "agentic_hyde":
        from .hyde import PROMPT
        config.extend(["hyde-vector-query-v1", sha256(PROMPT.encode()).hexdigest()])
    if strategy != "paragraph":
        config.append("chunk-strategy:" + strategy)
    return config


def saved_contexts(key, dataset, cases=None, search=None, *, preprocessing="current",
                   base_search=None, base_cases=None, reranker_name="bge", pipeline="standard", strategy="paragraph"):
    if strategy not in CHUNK_STRATEGIES:
        raise ValueError("Неизвестная стратегия чанкинга")
    if pipeline not in ("standard", "decomposed", "agentic", "agentic_hyde"):
        raise ValueError("Неизвестный pipeline")
    if pipeline in ("decomposed", "agentic", "agentic_hyde"):
        preprocessing = "experimental"
    if preprocessing not in ("current", "experimental"):
        raise ValueError("Неизвестная обработка BM25")
    if reranker_name not in ("bge", "cohere", "amazon", "qwen", "llm"):
        raise ValueError("Неизвестный реранкер")
    if dataset == "base" and (preprocessing == "experimental" or reranker_name != "bge" or strategy != "paragraph"):
        cases, search = base_cases, base_search
        if cases is None or key not in cases:
            raise ValueError("Вопрос не найден")
        with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as conn:
            label = conn.execute("SELECT reference,status FROM quality_labels WHERE id=?", (key,)).fetchone()
        if not label:
            raise ValueError("Эталон не найден")
        cases = {key: dict(cases[key], reference=label[0], reference_status=label[1])}
        dataset = "multi"

    if dataset == "base":
        if not DB.is_file():
            raise ValueError("Снимок поиска не найден")
        with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as conn:
            row = conn.execute("""SELECT s.payload,l.reference,l.status FROM snapshots s
                JOIN quality_labels l ON s.id=l.id WHERE s.id=?""", (key,)).fetchone()
        if not row:
            raise ValueError("Вопрос не найден")
        payload = json.loads(row[0])
        return dict(question=payload["user_input"], reference=row[1], status=row[2],
                    contexts=payload["retrieved_contexts"])
    if dataset != "multi" or cases is None or search is None or key not in cases:
        raise ValueError("Вопрос не найден")
    case = cases[key]
    config = retrieval_config(search, reranker_name, pipeline, strategy)
    fingerprint = snapshot_fingerprint(case["question"], config, preprocessing)
    with search.database.connect() as conn:
        present = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ragas_retrieval_snapshots'").fetchone()
        row = conn.execute("SELECT payload FROM ragas_retrieval_snapshots WHERE question_id=? AND fingerprint=?",
                           (key, fingerprint)).fetchone() if present else None
        has_traces = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ragas_retrieval_traces'").fetchone()
        trace_row = conn.execute("SELECT payload FROM ragas_retrieval_traces WHERE question_id=? AND fingerprint=? ORDER BY id DESC LIMIT 1",
                                 (key, fingerprint)).fetchone() if row and has_traces else None
    trace = json.loads(trace_row[0]) if trace_row else None
    return dict(question=case["question"], reference=case["reference"],
                status=case.get("reference_status", "draft"),
                contexts=json.loads(row[0]) if row else [],
                ranking=ranking_details(trace) if trace and pipeline == "standard" else None,
                branches=[{**branch, "ranking": ranking_details(branch)} for branch in trace.get("branches", [])] if trace and pipeline in ("decomposed", "agentic", "agentic_hyde") else None,
                agent=trace.get("agent") if trace and pipeline in ("agentic", "agentic_hyde") else None,
                plan=trace.get("plan") if trace else None,
                contexts_k=grouped_trace_contexts(trace["plan"], trace["branches"], K_CHUNKS_PER_SUBQUESTION) if trace and pipeline == "decomposed" else None,
                contexts_2k=grouped_trace_contexts(trace["plan"], trace["branches"], CHUNKS_PER_SUBQUESTION) if trace and pipeline == "decomposed" else None,
                k_limit=K_CHUNKS_PER_SUBQUESTION * len(trace["plan"]["subqueries"]) if trace and pipeline == "decomposed" else None,
                two_k_limit=CHUNKS_PER_SUBQUESTION * len(trace["plan"]["subqueries"]) if trace and pipeline == "decomposed" else None,
                route=trace.get("route") if trace else None,
                reranker=trace.get("config", {}).get("reranker", "bge") if trace else None)

def evaluate(key, k, selected, online=False, *, dataset="base", cases=None, search=None, reranker=None,
             preprocessing="current", base_search=None, base_reranker=None, base_cases=None, reranker_name="bge", pipeline="standard", strategy="paragraph"):
    if strategy not in CHUNK_STRATEGIES:
        raise ValueError("Неизвестная стратегия чанкинга")
    if pipeline not in ("standard", "decomposed", "agentic", "agentic_hyde"):
        raise ValueError("Неизвестный pipeline")
    if pipeline in ("decomposed", "agentic", "agentic_hyde"):
        preprocessing = "experimental"
    if preprocessing not in ("current", "experimental"):
        raise ValueError("Неизвестная обработка BM25")
    if reranker_name not in ("bge", "cohere", "amazon", "qwen", "llm"):
        raise ValueError("Неизвестный реранкер")
    valid_k = (type(k) is int and (1 <= k <= 10 or k in (15, 20))) or (pipeline == "decomposed" and k in ("dynamic", "double"))
    if not valid_k or not selected or any(x not in NAMES for x in selected):
        raise ValueError("Некорректные параметры")
    if dataset == "base" and (preprocessing == "experimental" or reranker_name != "bge" or strategy != "paragraph"):
        if base_cases is None or key not in base_cases:
            raise ValueError("Вопрос отсутствует")
        with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as conn:
            row = conn.execute("SELECT reference,status FROM quality_labels WHERE id=?", (key,)).fetchone()
        if not row:
            raise ValueError("Эталон отсутствует")
        case = dict(base_cases[key], reference=row[0], reference_status=row[1])
        return evaluate_multi(key, k, selected, online, {key:case}, base_search, base_reranker, preprocessing, reranker_name, pipeline, strategy)
    if not DB.is_file():
        raise ValueError("Некорректные параметры")
    if dataset == "multi":
        return evaluate_multi(key, k, selected, online, cases, search, reranker, preprocessing, reranker_name, pipeline, strategy)
    if dataset != "base":
        raise ValueError("Неизвестный набор")
    with sqlite3.connect(DB) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS ragas_retrieval_scores (
            fingerprint TEXT, metric TEXT, value REAL,
            PRIMARY KEY(fingerprint,metric))""")
        row = conn.execute("""SELECT s.payload,l.reference,l.status FROM snapshots s
            JOIN quality_labels l ON s.id=l.id WHERE s.id=?""", (key,)).fetchone()
        if not row:
            raise ValueError("Вопрос отсутствует")
        payload, reference, status = json.loads(row[0]), row[1], row[2]
        sample = dict(user_input=payload["user_input"], reference=reference,
                      retrieved_contexts=payload["retrieved_contexts"][:k])
        model = os.getenv("RAGAS_JUDGE_MODEL") or "gpt-6-luna"
        signature = sha256(json.dumps([sample, model, "ragas-0.4.4"], sort_keys=True).encode()).hexdigest()
        scores = dict(conn.execute("SELECT metric,value FROM ragas_retrieval_scores WHERE fingerprint=?", (signature,)))
        missing = [name for name in selected if name not in scores]
        if online and missing:
            if not os.getenv("OPENAI_API_KEY"):
                return dict(scores=scores, reference=reference, status=status, error="Не задан OPENAI_API_KEY.")
            try:
                for name in missing:
                    value = asyncio.run(score(name, sample, model))
                    if value is not None:
                        conn.execute("INSERT OR REPLACE INTO ragas_retrieval_scores VALUES (?,?,?)", (signature,name,value))
                        conn.commit()
                    scores[name] = value
            except Exception as exc:
                return dict(scores=scores, reference=reference, status=status,
                            error=f"Ошибка RAGAS ({type(exc).__name__}). Проверьте доступ к модели.")
        case = base_cases.get(key) if base_cases else None
        retrieval_metrics = _grade_retrieval(case, strategy, _legacy_hits(payload, strategy))
        return dict(scores=scores, reference=reference, status=status, missing=missing, judge=model,
                    retrieval_metrics=retrieval_metrics)


async def score(name, sample, model):
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextPrecisionWithReference, ContextRecall, ContextEntityRecall
    async with AsyncOpenAI(timeout=60, max_retries=1) as client:
        llm = llm_factory(model, client=client)
        cls = dict(context_precision=ContextPrecisionWithReference, context_recall=ContextRecall,
                   context_entity_recall=ContextEntityRecall)[name]
        args = dict(sample)
        if name == "context_entity_recall":
            args.pop("user_input")
        result = await cls(llm=llm).ascore(**args)
        value = float(result.value)
        return value if math.isfinite(value) else None


def snapshot_fingerprint(question, config, preprocessing):
    from vector_store.stanza_romanian import stanza_cache_version
    if preprocessing == "current":
        from .query_expansion import LEMMA_PROMPT
        version = sha256(LEMMA_PROMPT.encode()).hexdigest()
        return sha256(json.dumps([question, config, version, stanza_cache_version()], sort_keys=True).encode()).hexdigest()
    from .test_bm25_expansion import EXPERIMENT_PROMPT
    version = [os.getenv("OPENAI_CHAT_MODEL") or "gpt-4.1-mini",
               sha256(EXPERIMENT_PROMPT.encode()).hexdigest(), stanza_cache_version()]
    return sha256(json.dumps([question, config, preprocessing, version], sort_keys=True).encode()).hexdigest()


def evaluate_multi(key, k, selected, online, cases, search, reranker, preprocessing="current", reranker_name="bge", pipeline="standard", strategy="paragraph"):
    from .router import route_batch
    if key not in cases:
        raise ValueError("Вопрос отсутствует")
    case = cases[key]
    config = retrieval_config(search, reranker_name, pipeline, strategy)
    fingerprint = snapshot_fingerprint(case["question"], config, preprocessing)
    db = search.database
    with db.connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS ragas_retrieval_snapshots
                     (question_id TEXT, fingerprint TEXT, payload TEXT, PRIMARY KEY(question_id,fingerprint))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS ragas_retrieval_traces (
                     id INTEGER PRIMARY KEY, question_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
                     created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                     payload TEXT NOT NULL)""")
        row = conn.execute("SELECT payload FROM ragas_retrieval_snapshots WHERE question_id=? AND fingerprint=?",
                           (key,fingerprint)).fetchone()
        traced = conn.execute("SELECT payload FROM ragas_retrieval_traces WHERE question_id=? AND fingerprint=? ORDER BY id DESC LIMIT 1",
                              (key, fingerprint)).fetchone()
    if row and (traced or not online):
        contexts = json.loads(row[0])
        trace = json.loads(traced[0]) if traced else None
    elif not online:
        return dict(scores={}, missing=selected, error=None, status="draft", snapshot_missing=True)
    else:
        stage = "LLM Router"
        try:
            if pipeline in ("decomposed", "agentic", "agentic_hyde"):
                from .decomposition import rrf_merge, plan_batch, rank_parts
                stage = "подготовка подвопросов"
                if pipeline in ("agentic", "agentic_hyde"):
                    from .agentic import plan_batch as agent_plan
                    plan = agent_plan(db, {key: case["question"]})[key]
                else:
                    plan = plan_batch(db, {key: case["question"]}, normalize=True, cache_only=False, romanian=True)[key]
                branches = []
                stage = "поиск по подвопросам"
                def search_parts(parts):
                    start = len(branches)
                    from .agentic import RERANK_DEPTH
                    rankings = rank_parts(parts, search, key, reranker,
                                          RERANK_DEPTH if pipeline in ("agentic", "agentic_hyde") else RETRIEVAL_PER_SUBQUESTION,
                                          bm25_preprocessing="experimental", traces=branches, strategy=strategy,
                                          hyde=pipeline == "agentic_hyde")
                    if pipeline in ("agentic", "agentic_hyde"):
                        for branch in branches[start:]:
                            branch["attempt"] = "retry" if start else "initial"
                    return rankings
                if pipeline in ("agentic", "agentic_hyde"):
                    from .agentic import run
                    agent = run(plan["subqueries"], search_parts, original_question=case["question"])
                    merged = agent["hits"]
                else:
                    rankings = search_parts(plan["subqueries"])
                    merged = rrf_merge(rankings, limit=RETRIEVAL_PER_SUBQUESTION * len(rankings), rrf_k=1)
                contexts = [hit["chunk"]["embedding_text"] for hit in merged]
                trace = {"question_id": key, "question": case["question"], "reference": case["reference"],
                         "preprocessing": preprocessing, "pipeline": pipeline, "plan": plan,
                         "config": {"reranker": reranker_name, "strategy": strategy, "collection": config[0]},
                         "merge": ({"method": "balanced", "per_branch": 5} if pipeline in ("agentic", "agentic_hyde") else {"method": "rrf", "rrf_k": 1}),
                         "branches": branches}
                if pipeline in ("agentic", "agentic_hyde"):
                    trace.update(final=merged, agent={name: agent[name] for name in
                                 ("initial", "final", "context_status", "coverage", "coverage_history", "retried_branches",
                                  "final_retry_branches", "query_history")})
            else:
                contexts, trace = None, None
            if pipeline == "standard":
                contexts, trace = _standard_retrieval(key, case, search, reranker, preprocessing, reranker_name, config, strategy)
            with db.connect() as conn:
                conn.execute("INSERT OR REPLACE INTO ragas_retrieval_snapshots VALUES (?,?,?)",
                             (key,fingerprint,json.dumps(contexts,ensure_ascii=False)))
                conn.execute("INSERT INTO ragas_retrieval_traces (question_id,fingerprint,payload) VALUES (?,?,?)",
                             (key, fingerprint, json.dumps(trace, ensure_ascii=False)))
        except Exception as exc:
            if isinstance(exc, ValueError) and str(exc) in ("Модель вернула пустой текст для обработки BM25",
                    "Ответ LLM для BM25 превышает 6000 символов"):
                return dict(scores={},error=f"Ошибка на этапе «{stage}». {exc}.")
            if type(exc).__name__ == "AccessDeniedException":
                return dict(scores={},error=f"Amazon Bedrock отклонил доступ на этапе «{stage}». Обновите токен AWS и проверьте регион и доступ к Cohere v4.")
            return dict(scores={},error=f"Ошибка на этапе «{stage}» ({type(exc).__name__}). Проверьте Qdrant и настройки моделей.")
    if pipeline in ("decomposed", "agentic", "agentic_hyde") and not trace:
        return dict(scores={}, missing=selected, error=None, status="draft", snapshot_missing=True)
    if k == "dynamic":
        selected_contexts = grouped_trace_contexts(trace["plan"], trace["branches"], K_CHUNKS_PER_SUBQUESTION)
    elif k == "double":
        selected_contexts = grouped_trace_contexts(trace["plan"], trace["branches"], CHUNKS_PER_SUBQUESTION)
    else:
        selected_contexts = contexts[:k]
    sample = dict(user_input=case["question"], reference=case["reference"], retrieved_contexts=selected_contexts)
    judge = os.getenv("RAGAS_JUDGE_MODEL") or "gpt-6-luna"
    cache_input = [sample, judge, "ragas-0.4.4"]
    if pipeline in ("decomposed", "agentic", "agentic_hyde"):
        cache_input.append(fingerprint)
    elif reranker_name == "cohere":
        cache_input.append("cohere.rerank-v3-5:0:eu-central-1:v1")
    elif reranker_name == "amazon":
        from retrieval.reranker import AmazonReranker
        cache_input.append(AmazonReranker.version)
    elif reranker_name == "llm":
        from retrieval.reranker import LlmReranker
        cache_input.append(LlmReranker().version)
    elif reranker_name == "qwen":
        from retrieval.reranker import QwenReranker
        cache_input.append(QwenReranker.version)
    if strategy != "paragraph":
        cache_input.append(fingerprint)
    if preprocessing != "current":
        cache_input.append(preprocessing)
    signature = sha256(json.dumps(cache_input, sort_keys=True).encode()).hexdigest()
    with db.connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS ragas_retrieval_scores
                     (fingerprint TEXT, metric TEXT, value REAL, PRIMARY KEY(fingerprint,metric))""")
        scores = dict(conn.execute("SELECT metric,value FROM ragas_retrieval_scores WHERE fingerprint=?", (signature,)))
        if online:
            try:
                for name in selected:
                    if name in scores:
                        continue
                    value = asyncio.run(score(name,sample,judge))
                    if value is not None:
                        conn.execute("INSERT OR REPLACE INTO ragas_retrieval_scores VALUES (?,?,?)", (signature,name,value))
                        conn.commit()
                    scores[name]=value
            except Exception as exc:
                return dict(scores=scores,error=f"Ошибка RAGAS ({type(exc).__name__}). Проверьте доступ к модели.")
    return dict(scores=scores, reference=case["reference"], status=case.get("reference_status","draft"), judge=judge,
                retrieval_metrics=_grade_retrieval(case, strategy, _trace_hits(trace, contexts)),
                context_count=len(sample["retrieved_contexts"]),
                k_limit=(K_CHUNKS_PER_SUBQUESTION if k != "double" else CHUNKS_PER_SUBQUESTION) * len(trace["plan"]["subqueries"]) if trace and pipeline == "decomposed" else None)


def _standard_retrieval(key, case, search, reranker, preprocessing, reranker_name, config, strategy="paragraph"):
    from .router import route_batch
    db = search.database
    route = route_batch(db, {key:case["question"]})["routes"][key]
    if preprocessing == "experimental":
        from .test_bm25_expansion import prepare_test
        prepare_test(case["question"], database=db, question_id=key, online=True)
    options = {"bm25_preprocessing": "experimental"} if preprocessing == "experimental" else {}
    trace = {"question_id": key, "question": case["question"], "reference": case["reference"],
             "reference_status": case.get("reference_status", "draft"), "preprocessing": preprocessing,
             "config": {"collection": config[0], "embedding_model": config[1],
                        "dimensions": config[2], "qdrant_url": config[3],
                        "method": config[4], "rrf_k": config[5], "candidate_limit": 20,
                        "reranker": reranker_name},
             "route": route}
    hits = search(case["question"], strategy, "hybrid_stanza_llm",
                  question_id=key, limit=20, rrf_k=1, trace=trace, **options)
    if route == "general":
        hits = reranker.rank(case["question"], hits, 20)
    trace["bge"] = hits if route == "general" and reranker_name == "bge" else None
    trace["reranked"] = hits if route == "general" else None
    trace["final"] = hits
    contexts = [hit["chunk"]["embedding_text"] for hit in hits]
    return contexts, trace
