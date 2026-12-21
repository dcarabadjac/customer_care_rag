"""RAGAS evaluation of a saved retriever snapshot."""
import asyncio
from hashlib import sha256
import json
import math
import os
import sqlite3
from pathlib import Path

DB = Path("data/retriever_quality.sqlite3")
NAMES = ("context_precision", "context_recall", "context_entity_recall")


def list_questions(dataset="base", cases=None):
    if dataset == "multi":
        return [dict(id=k, question=c["question"], reference=c["reference"],
                     status=c.get("reference_status", "draft")) for k,c in cases.items()]
    if dataset != "base":
        raise ValueError("Неизвестный набор")

    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as conn:
        return [dict(id=key, question=json.loads(raw)["user_input"],
                     reference=reference, status=status)
                for key, raw, reference, status in conn.execute(
                    "SELECT s.id,s.payload,l.reference,l.status FROM snapshots s JOIN quality_labels l ON s.id=l.id ORDER BY s.id")]



def saved_contexts(key, dataset, cases=None, search=None, *, preprocessing="current",
                   base_search=None, base_cases=None):
    if preprocessing not in ("current", "experimental"):
        raise ValueError("Неизвестная обработка BM25")
    if dataset == "base" and preprocessing == "experimental":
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
    config = [search.collections["paragraph"], search.embedding_model, search.dimensions,
              search.qdrant_url, "hybrid_stanza_llm", 1, "router-bge20", 1]
    fingerprint = snapshot_fingerprint(case["question"], config, preprocessing)
    with search.database.connect() as conn:
        present = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ragas_retrieval_snapshots'").fetchone()
        row = conn.execute("SELECT payload FROM ragas_retrieval_snapshots WHERE question_id=? AND fingerprint=?",
                           (key, fingerprint)).fetchone() if present else None
    return dict(question=case["question"], reference=case["reference"],
                status=case.get("reference_status", "draft"),
                contexts=json.loads(row[0]) if row else [])

def evaluate(key, k, selected, online=False, *, dataset="base", cases=None, search=None, reranker=None,
             preprocessing="current", base_search=None, base_reranker=None, base_cases=None):
    if preprocessing not in ("current", "experimental"):
        raise ValueError("Неизвестная обработка BM25")
    if dataset == "base" and preprocessing == "experimental":
        if base_cases is None or key not in base_cases:
            raise ValueError("Вопрос отсутствует")
        with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as conn:
            row = conn.execute("SELECT reference,status FROM quality_labels WHERE id=?", (key,)).fetchone()
        if not row:
            raise ValueError("Эталон отсутствует")
        case = dict(base_cases[key], reference=row[0], reference_status=row[1])
        return evaluate_multi(key, k, selected, online, {key:case}, base_search, base_reranker, preprocessing)
    if not DB.is_file() or type(k) is not int or k not in (1, 3, 5, 10, 15, 20) or not selected or any(x not in NAMES for x in selected):
        raise ValueError("Некорректные параметры")
    if dataset == "multi":
        return evaluate_multi(key, k, selected, online, cases, search, reranker, preprocessing)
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
        return dict(scores=scores, reference=reference, status=status, missing=missing, judge=model)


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
    if preprocessing == "current":
        return sha256(json.dumps([question, config], sort_keys=True).encode()).hexdigest()
    from .test_bm25_expansion import EXPERIMENT_PROMPT
    version = [os.getenv("OPENAI_CHAT_MODEL") or "gpt-4.1-mini",
               sha256(EXPERIMENT_PROMPT.encode()).hexdigest(), os.getenv("STANZA_CACHE_VERSION", "ro-v1")]
    return sha256(json.dumps([question, config, preprocessing, version], sort_keys=True).encode()).hexdigest()


def evaluate_multi(key, k, selected, online, cases, search, reranker, preprocessing="current"):
    from .router import route_batch
    if key not in cases:
        raise ValueError("Вопрос отсутствует")
    case = cases[key]
    config = [search.collections["paragraph"], search.embedding_model, search.dimensions,
              search.qdrant_url, "hybrid_stanza_llm", 1, "router-bge20", 1]
    fingerprint = snapshot_fingerprint(case["question"], config, preprocessing)
    db = search.database
    with db.connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS ragas_retrieval_snapshots
                     (question_id TEXT, fingerprint TEXT, payload TEXT, PRIMARY KEY(question_id,fingerprint))""")
        row = conn.execute("SELECT payload FROM ragas_retrieval_snapshots WHERE question_id=? AND fingerprint=?",
                           (key,fingerprint)).fetchone()
    if row:
        contexts = json.loads(row[0])
    elif not online:
        return dict(scores={}, missing=selected, error=None, status="draft", snapshot_missing=True)
    else:
        stage = "LLM Router"
        try:
            route = route_batch(db, {key:case["question"]})["routes"][key]
            if preprocessing == "experimental":
                stage = "LLM и Stanza для BM25"
                from .test_bm25_expansion import prepare_test
                prepare_test(case["question"], database=db, question_id=key, online=True)
            stage = "гибридный поиск"
            options = {"bm25_preprocessing": "experimental"} if preprocessing == "experimental" else {}
            hits = search(case["question"], "paragraph", "hybrid_stanza_llm",
                          question_id=key, limit=20, rrf_k=1, **options)
            if route == "general":
                stage = "локальный BGE"
                hits = reranker.rank(case["question"], hits, 20)
            contexts = [hit["chunk"]["embedding_text"] for hit in hits]
            with db.connect() as conn:
                conn.execute("INSERT OR REPLACE INTO ragas_retrieval_snapshots VALUES (?,?,?)",
                             (key,fingerprint,json.dumps(contexts,ensure_ascii=False)))
        except Exception as exc:
            if isinstance(exc, ValueError) and str(exc) in ("Модель вернула пустой текст для обработки BM25",
                    "Ответ LLM для BM25 превышает 6000 символов"):
                return dict(scores={},error=f"Ошибка на этапе «{stage}». {exc}.")
            if type(exc).__name__ == "AccessDeniedException":
                return dict(scores={},error=f"Amazon Bedrock отклонил доступ на этапе «{stage}». Обновите токен AWS и проверьте регион и доступ к Cohere v4.")
            return dict(scores={},error=f"Ошибка на этапе «{stage}» ({type(exc).__name__}). Проверьте Qdrant и настройки моделей.")
    sample = dict(user_input=case["question"], reference=case["reference"], retrieved_contexts=contexts[:k])
    judge = os.getenv("RAGAS_JUDGE_MODEL") or "gpt-6-luna"
    cache_input = [sample, judge, "ragas-0.4.4"]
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
    return dict(scores=scores, reference=case["reference"], status=case.get("reference_status","draft"), judge=judge)
