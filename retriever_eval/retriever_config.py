"""Shared retrieval settings and saved snapshots for evaluation and generation."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json

CHUNKING = ("paragraph", "section_with_parent", "sliding_window", "semantic", "semantic_080")
PIPELINES = ("standard", "decomposed", "agentic", "agentic_hyde")
METHODS = ("semantic", "bm25", "bm25_stanza_llm", "hybrid_stanza_llm")
RERANKERS = ("bge", "cohere", "amazon", "qwen", "llm")
MODES = ("off", "on", "llm", "oracle")


@dataclass(frozen=True)
class RetrieverConfig:
    pipeline: str = "decomposed"
    strategy: str = "paragraph"
    method: str = "hybrid_stanza_llm"
    embedding_model: str = ""
    dimensions: int = 1536
    reranker: str = "bge"
    rerank_mode: str = "llm"
    candidate_depth: int = 20
    top_k: int = 10
    per_subquestion: int = 5

    def __post_init__(self):
        if (self.pipeline not in PIPELINES or self.strategy not in CHUNKING
                or self.method not in METHODS or self.reranker not in RERANKERS
                or self.rerank_mode not in MODES or self.candidate_depth not in (10, 20, 30, 50)
                or self.top_k not in (5, 10) or self.per_subquestion != 5
                or type(self.dimensions) is not int or self.dimensions <= 0
                or (self.pipeline.startswith("agentic") and self.rerank_mode == "oracle")):
            raise ValueError("Некорректная конфигурация Retriever.")

    def snapshot_settings(self):
        values = asdict(self)
        values.pop("top_k")
        return values


def fingerprint(question, search, config):
    from .ragas_quality import retrieval_config, snapshot_fingerprint
    base = retrieval_config(search, config.reranker, config.pipeline, config.strategy)
    return snapshot_fingerprint(question, [*base, "shared-retriever-v1", config.snapshot_settings()],
                                "experimental")


def snapshot(case, search, reranker, config, *, online=False):
    """Load or build a snapshot. Top-K selects a prefix of the same ranking."""
    from .ragas_quality import _trace_hits
    fp = fingerprint(case["question"], search, config)
    db = search.database
    with db.connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS ragas_retrieval_snapshots
            (question_id TEXT, fingerprint TEXT, payload TEXT, PRIMARY KEY(question_id,fingerprint))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS ragas_retrieval_traces
            (id INTEGER PRIMARY KEY, question_id TEXT NOT NULL, fingerprint TEXT NOT NULL,
             created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), payload TEXT NOT NULL)""")
        row = conn.execute("""SELECT s.payload,t.payload FROM ragas_retrieval_snapshots s
            JOIN ragas_retrieval_traces t ON s.question_id=t.question_id AND s.fingerprint=t.fingerprint
            WHERE s.question_id=? AND s.fingerprint=? ORDER BY t.id DESC LIMIT 1""",
                           (case["id"], fp)).fetchone()
    if row:
        contexts, trace = map(json.loads, row)
        hits = _trace_hits(trace, contexts)
        if hits is not None:
            return fp, hits[:config.top_k]
    if not online:
        return fp, None

    from .router import route_batch
    from .decomposition import plan_batch, rank_parts, rrf_merge
    q, key = case["question"], case["id"]
    branches = []
    if config.pipeline == "standard":
        route = (route_batch(db, {key: q})["routes"][key] if config.rerank_mode == "llm"
                 else "general")
        use_rank = (config.rerank_mode == "on" or
                    config.rerank_mode == "llm" and route == "general" or
                    config.rerank_mode == "oracle" and case.get("kind") != "tariff")
        options = {"bm25_preprocessing": "experimental"} if config.method in (
            "hybrid_stanza_llm", "bm25_stanza_llm") else {}
        if options:
            from .test_bm25_expansion import prepare_test
            prepare_test(q, database=db, question_id=key, online=True)
        hits = search(q, config.strategy, config.method, question_id=key,
                      limit=config.candidate_depth if use_rank else 10, rrf_k=1, **options)
        hits = reranker.rank(q, hits, 10) if use_rank else hits[:10]
        trace = {"pipeline": "configured", "route": route, "final": hits}
    else:
        agentic = config.pipeline.startswith("agentic")
        if agentic:
            from .agentic import plan_batch as agent_plan
            plan = agent_plan(db, {key: q})[key]
        else:
            plan = plan_batch(db, {key: q}, normalize=True, cache_only=False, romanian=True)[key]

        def search_parts(parts):
            return rank_parts(parts, search, key, reranker, 20 if agentic else config.per_subquestion,
                              bm25_preprocessing="experimental", traces=branches,
                              strategy=config.strategy, method=config.method,
                              rerank_mode=config.rerank_mode, candidate_limit=config.candidate_depth,
                              oracle_kind=case.get("kind"), hyde=config.pipeline == "agentic_hyde")
        if agentic:
            from .agentic import run
            agent = run(plan["subqueries"], search_parts, original_question=q)
            hits = agent["hits"]
        else:
            rankings = search_parts(plan["subqueries"])
            hits = rrf_merge(rankings, limit=10, rrf_k=1)
        trace = {"pipeline": "configured", "plan": plan, "branches": branches, "final": hits}
    contexts = [h["chunk"]["embedding_text"] for h in hits]
    trace["config"] = asdict(config)
    with db.connect() as conn:
        conn.execute("INSERT OR REPLACE INTO ragas_retrieval_snapshots VALUES (?,?,?)",
                     (key, fp, json.dumps(contexts, ensure_ascii=False)))
        conn.execute("INSERT INTO ragas_retrieval_traces(question_id,fingerprint,payload) VALUES (?,?,?)",
                     (key, fp, json.dumps(trace, ensure_ascii=False)))
    return fp, hits[:config.top_k]


def evaluate_shared(case, search, reranker, config, metrics, *, online=False):
    """Score the same saved ranking that generation consumes."""
    import asyncio
    from .ragas_quality import NAMES, score
    from .judge import judge_model
    if not metrics or any(name not in NAMES for name in metrics):
        raise ValueError("Неизвестные метрики Retriever.")
    fp, hits = snapshot(case, search, reranker, config, online=online)
    if hits is None:
        return dict(scores={}, missing=metrics, snapshot_missing=True)
    contexts = [h["chunk"]["embedding_text"] for h in hits]
    reference = case.get("reference")
    if not reference:
        raise ValueError("Нет эталонного ответа.")
    sample = dict(user_input=case["question"], reference=reference, retrieved_contexts=contexts)
    judge = judge_model()
    signature = sha256(json.dumps(["shared-v1", fp, config.top_k, sample, judge,
                                   "ragas-0.4.4"], sort_keys=True).encode()).hexdigest()
    with search.database.connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS ragas_retrieval_scores
            (fingerprint TEXT, metric TEXT, value REAL, PRIMARY KEY(fingerprint,metric))""")
        scores = dict(conn.execute("SELECT metric,value FROM ragas_retrieval_scores WHERE fingerprint=?",
                                   (signature,)))
    if online:
        for name in metrics:
            if name not in scores:
                value = asyncio.run(score(name, sample, judge))
                if value is not None:
                    scores[name] = value
                    with search.database.connect() as conn:
                        conn.execute("INSERT OR REPLACE INTO ragas_retrieval_scores VALUES (?,?,?)",
                                     (signature, name, value))
    from .ragas_quality import _grade_retrieval
    _, full_hits = snapshot(case, search, reranker, replace(config, top_k=10), online=False)
    return dict(scores=scores, missing=[m for m in metrics if m not in scores], judge=judge,
                context_count=len(contexts), fingerprint=fp,
                retrieval_metrics=_grade_retrieval(case, config.strategy, full_hits or hits))
