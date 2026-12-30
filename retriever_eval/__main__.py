"""Run the retriever evaluation interface on 127.0.0.1."""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import sqlite3
from threading import Lock
from types import SimpleNamespace
import unicodedata
from urllib.parse import parse_qs, urlsplit

from embedding.providers import COHERE_MODEL, LOCAL_E5_MODEL, MODELS, TITAN_MODEL, create_embeddings
from retrieval.reranker import AmazonReranker, CohereReranker, LocalReranker, QwenReranker, LlmReranker, RerankError
from .database import DEFAULT_DB, QuestionDB
from .statistics import StatisticsCache
from .noise import BASE_MODES, NOISE_MODES, VARIANTS, dataset, evaluate
from .router import RouterError, route_batch
from .query_expansion import QueryExpansionError, expand_question


STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html"),
    "/noise": ("noise.html", "text/html"),
    "/noise.js": ("noise.js", "text/javascript"),
    "/app.js": ("app.js", "text/javascript"),
    "/app.css": ("app.css", "text/css"),
}
HYBRID_METHODS = ("hybrid_stanza_llm",)
LEXICAL_METHODS = ("bm25", "bm25_stanza_llm")
STANZA_METHODS = ("bm25_stanza_llm", "hybrid_stanza_llm")
METHODS = (*HYBRID_METHODS, "semantic", *LEXICAL_METHODS)
DEFAULT_RRF_K = 1
DEFAULT_RRF_VALUES = (0, 1, 5, 10, 20, 40, 60, 100, 200)
COLLECTION_STEMS = {
    "paragraph": "chunks",
    "section_with_parent": "chunks_section_with_parent",
    "sliding_window": "chunks_sliding_window",
    "semantic": "chunks_semantic",
    "semantic_080": "chunks_semantic_080",
}
STRATEGIES = tuple(COLLECTION_STEMS)
PRIMARY_LIMIT = 5
LIMIT = 10


def lemmas(database, question_id, text):
    from vector_store.stanza_romanian import stanza_cache_version, stanza_lemma_text

    if database is None:
        return stanza_lemma_text(text)
    version = stanza_cache_version()
    return database.process(question_id, "stanza", text, version, stanza_lemma_text)


def normalize_evidence(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def evidence_matches(case, chunk):
    metadata = chunk["metadata"]
    if metadata["source"] != case["expected_document"] or metadata["kind"] != case["kind"]:
        return False
    if not set(metadata["pages"]).intersection(case["expected_pages"]):
        return False
    text = normalize_evidence(chunk["embedding_text"])
    return all(normalize_evidence(fragment) in text for fragment in case["evidence"])


def grade(case, strategy, hits):
    expected = {
        chunk["id"]: chunk["evidence_ids"]
        for chunk in case["expected_chunks"][strategy]
    }
    required = set(range(1, len(case["evidence"]) + 1))
    found = set()
    found_at_10 = set()
    first_rank = None
    for rank, hit in enumerate(hits, 1):
        chunk = hit["chunk"]
        covered = expected.get(chunk["id"], [])
        if not covered and evidence_matches(case, chunk):
            covered = sorted(required)
        if covered:
            first_rank = first_rank or rank
            if rank <= LIMIT:
                found_at_10.update(covered)
            if rank <= PRIMARY_LIMIT:
                found.update(covered)
        hit["evidence_ids"] = covered
    hit_at_5 = first_rank is not None and first_rank <= PRIMARY_LIMIT
    return {
        "hit": hit_at_5,
        "hit_at_10": first_rank is not None and first_rank <= LIMIT,
        "first_rank": first_rank,
        "reciprocal_rank": 1 / first_rank if hit_at_5 else 0,
        "reciprocal_rank_at_10": 1 / first_rank if first_rank and first_rank <= LIMIT else 0,
        "complete": found == required,
        "complete_at_10": found_at_10 == required,
        "missing_evidence_ids": sorted(required - found),
    }


class MissingCollection(Exception):
    pass


class StanzaIndexUnavailable(Exception):
    pass


_client_lock = Lock()


def reload_aws(searches):
    from dotenv import dotenv_values

    values = dotenv_values(Path.cwd() / ".env", interpolate=False)
    token = values.get("BEDROCK_KEY")
    if not token or not token.strip():
        raise ValueError("Missing Bedrock token")
    with _client_lock:
        os.environ["BEDROCK_KEY"] = token.strip()
        for model in (COHERE_MODEL, TITAN_MODEL):
            for search in searches.get(model, {}).values():
                search._client = None


class Search:
    def __init__(self, qdrant_url, collections, embedding_model, aws_region=None, *, dimensions=None, database=None):
        self.database = database
        self.qdrant_url = qdrant_url
        self.collections = collections
        self.embedding_model = embedding_model
        if dimensions is None and database is not None:
            dimensions = MODELS[embedding_model].dimensions
        self.dimensions = dimensions
        self.aws_region = aws_region
        self.embedding_lock = Lock()
        self.embedding_cache = OrderedDict()
        self._client = None

    def _lookup(self, entry):
        if entry in self.embedding_cache:
            self.embedding_cache.move_to_end(entry)
            return self.embedding_cache[entry]
        if self.database:
            return self.database.vector(*entry, self.embedding_model, self.dimensions)

    def embed_query(self, question, *, question_id=None):
        entry = (question_id, question)
        with self.embedding_lock:
            vector = self._lookup(entry)
            if vector is None:
                vector = self._embedding_client().embed_query(question)
                self._store_embeddings([entry], [vector])
            return vector

    def _store_embeddings(self, entries, vectors):
        if len(entries) != len(vectors):
            raise ValueError("Embedding provider returned an unexpected number of vectors")
        if self.database:
            self.database.save_vectors(entries, vectors, self.embedding_model, self.dimensions)
        self.embedding_cache.update(zip(entries, vectors, strict=True))
        while len(self.embedding_cache) > 256:
            self.embedding_cache.popitem(last=False)

    def prefetch_embeddings(self, questions, ids=None):
        if ids is None:
            ids = [None] * len(questions)
        with self.embedding_lock:
            entries = dict.fromkeys(zip(ids, questions, strict=True))
            missing = [entry for entry in entries if self._lookup(entry) is None]
            if not missing:
                return
            texts = [text for _, text in missing]
            client = self._embedding_client()
            if self.embedding_model == COHERE_MODEL:
                vectors = client.embed_queries(texts)
            elif self.embedding_model == TITAN_MODEL:
                vectors = [client.embed_query(text) for text in texts]
            else:
                vectors = client.embed_documents(texts)
            self._store_embeddings(missing, vectors)

    def prepare_batch(self, cases, ids, method):
        questions = [cases[key]["question"] for key in ids]
        if method in STANZA_METHODS:
            with ThreadPoolExecutor(max_workers=20) as pool:
                list(pool.map(partial(self.prepare, method=method), ids, questions))
        if method not in LEXICAL_METHODS:
            self.prefetch_embeddings(questions, ids)

    def prepare(self, question_id, question, method):
        if method not in STANZA_METHODS:
            return question, None
        expanded = expand_question(question, lemma_mode=True, database=self.database,
                                   question_id=question_id)
        return expanded, lemmas(self.database, question_id, expanded)

    def _embedding_client(self):
        with _client_lock:
            if self._client is None:
                self._client = create_embeddings(
                    self.embedding_model, dimensions=self.dimensions, aws_region=self.aws_region,
                    openai_options={"request_timeout": 30, "max_retries": 0},
                )
            return self._client

    def __call__(self, question, strategy, method, *, rrf_values=None, rrf_k=DEFAULT_RRF_K,
                 expansion_result=None, question_id=None, limit=LIMIT, bm25_preprocessing="current", trace=None,
                 vector_question=None):
        if method not in METHODS:
            raise ValueError("Unknown search method")
        from qdrant_client import QdrantClient

        from retrieval import hybrid_search
        from retrieval.hybrid import fuse_rrf, hybrid_candidates
        from vector_store.qdrant import MissingStanzaIndex, QdrantVectorStore

        client = QdrantClient(url=self.qdrant_url, timeout=10)
        try:
            collection = self.collections[strategy]
            if not client.collection_exists(collection):
                raise MissingCollection(collection)
            store = QdrantVectorStore(client, collection)
            model = self
            if vector_question is not None:
                model = SimpleNamespace(embed_query=lambda _: self.embed_query(vector_question, question_id=question_id))
            elif self.database:
                model = SimpleNamespace(embed_query=partial(self.embed_query, question_id=question_id))
            keyword_search = store.search_keywords
            if method in STANZA_METHODS:
                if bm25_preprocessing == "experimental":
                    from .test_bm25_expansion import prepare_test
                    result = prepare_test(question, database=self.database, question_id=question_id, online=True)
                    expanded, normalized = result["combined"], result["stanza"]
                elif bm25_preprocessing == "current":
                    expanded, normalized = self.prepare(question_id, question, method)
                else:
                    raise ValueError("Неизвестная обработка BM25")
                if trace is not None:
                    trace["query_processing"] = {"expanded": expanded, "normalized": normalized}
                if expansion_result is not None:
                    expansion_result["expanded_question"] = expanded
                    expansion_result["normalized_question"] = normalized

                def keyword_search(text, *, limit):
                    return store.search_stanza_keywords(normalized, limit=limit, prepared=True)

            if rrf_values is not None:
                candidates = hybrid_candidates(question, model, store, keyword_search)
                return {
                    k: [asdict(hit) for hit in fuse_rrf(*candidates, limit=PRIMARY_LIMIT, rrf_k=k)]
                    for k in rrf_values
                }
            if method in LEXICAL_METHODS:
                chunks = keyword_search(question, limit=limit)
                result = [{"chunk": asdict(chunk), "score": None} for chunk in chunks]
                if trace is not None:
                    trace["bm25"] = result
                return result
            if method == "semantic":
                hits = store.search(model.embed_query(question), limit=limit)
                if trace is not None:
                    trace["semantic"] = [asdict(hit) for hit in hits]
            else:
                if trace is None:
                    hits = hybrid_search(question, model, store, keyword_search, limit=limit, rrf_k=rrf_k,
                                         candidate_limit=max(20, limit))
                else:
                    semantic_hits = store.search(model.embed_query(question), limit=max(20, limit))
                    keyword_chunks = keyword_search(question, limit=max(20, limit))
                    trace["semantic"] = [asdict(hit) for hit in semantic_hits]
                    trace["bm25"] = [{"chunk": asdict(chunk), "score": None} for chunk in keyword_chunks]
                    hits = fuse_rrf([hit.chunk for hit in semantic_hits], keyword_chunks,
                                    limit=limit, rrf_k=rrf_k)
                    trace["rrf"] = [asdict(hit) for hit in hits]
            return [asdict(hit) for hit in hits]
        except MissingStanzaIndex as exc:
            raise StanzaIndexUnavailable(collection) from exc
        finally:
            client.close()


def dataset_path(path, prefix):
    """Remove a dataset prefix while retaining a valid root path and query."""
    remainder = path[len(prefix):]
    return remainder if remainder.startswith('/') else '/' + remainder


def create_handler(cases, collections, searches, default_model, database=None, *, has_employee=False):
    supported_strategies = {s for s in STRATEGIES if all(s in c["expected_chunks"] for c in cases.values())}
    collections = {model: {size: {s: name for s, name in names.items() if s in supported_strategies}
                           for size, names in variants.items()}
                   for model, variants in collections.items()}
    collections = {model: variants for model, variants in collections.items()
                   if any(variants.values())}
    searches = {model: {size: Search(searches[model][size].qdrant_url, names, model,
                                     searches[model][size].aws_region, dimensions=size, database=database)
                        for size, names in variants.items()}
                for model, variants in collections.items()}
    if default_model not in collections:
        default_model = next(iter(collections))
    multi_cases = multi_search = multi_reranker = None
    ragas_sets = {}
    if has_employee:
        multi_db = QuestionDB(Path("data/multi_evidence_pilot.sqlite3"))
        multi_cases = multi_db.load(Path("eval/multi_evidence/pilot.jsonl"))
        multi_search = Search(searches[COHERE_MODEL][1536].qdrant_url,
                              {s: collections[COHERE_MODEL][1536][s] for s in collections[COHERE_MODEL][1536]},
                              COHERE_MODEL, aws_region=searches[COHERE_MODEL][1536].aws_region,
                              dimensions=1536, database=multi_db)
        multi_reranker = LocalReranker(multi_db)
        ro_db = QuestionDB(Path("data/multi_evidence_pilot_ro.sqlite3"))
        ro_cases = ro_db.load(Path("eval/multi_evidence/pilot_ro.jsonl"))
        ro_search = Search(multi_search.qdrant_url, multi_search.collections, COHERE_MODEL,
                           aws_region=multi_search.aws_region, dimensions=1536, database=ro_db)
        ragas_sets = {"multi": (multi_cases, multi_search, multi_reranker),
                      "multi_ro": (ro_cases, ro_search, LocalReranker(ro_db))}
    statistics = StatisticsCache(database, cases) if database else None
    reranker = LocalReranker(database) if database else None
    cohere_reranker = CohereReranker()
    amazon_reranker = AmazonReranker()
    llm_reranker = LlmReranker()
    qwen_reranker = QwenReranker(database or multi_db) if database or has_employee else None
    model_collections = {model: variants[MODELS[model].dimensions] for model, variants in collections.items()}
    noise_rows = {v: dataset(cases, v) for v in VARIANTS}
    catalog = [
        {**{name: case[name] for name in ("id", "question", "language", "kind")},
         "noise_type": case.get("noise_type"), "evidence_count": len(case["evidence"]),
         "scope": "compound" if case.get("components") else "original"}
        for case in cases.values()
    ]

    def shared_resources(dataset, raw):
        from .retriever_config import RetrieverConfig
        if not isinstance(raw, dict):
            raise ValueError("Некорректная конфигурация Retriever.")
        try:
            config = RetrieverConfig(**raw)
            template = searches[config.embedding_model][config.dimensions]
        except (TypeError, KeyError) as exc:
            raise ValueError("Модель или размерность недоступна.") from exc
        if dataset == "base":
            selected_cases, selected_db = cases, database
        else:
            selected_cases, original, _ = ragas_sets.get(dataset, (None, None, None))
            selected_db = original.database if original else None
        if not selected_cases or not selected_db or config.strategy not in template.collections:
            raise ValueError("Конфигурация недоступна для выбранного набора.")
        search = Search(template.qdrant_url, template.collections, config.embedding_model,
                        template.aws_region, dimensions=config.dimensions, database=selected_db)
        ranker = {"bge": LocalReranker(selected_db), "cohere": cohere_reranker,
                  "amazon": amazon_reranker, "qwen": qwen_reranker, "llm": llm_reranker}[config.reranker]
        return config, selected_cases, search, ranker

    def shared_case(selected_cases, key, dataset):
        if key not in selected_cases:
            raise ValueError("Вопрос отсутствует.")
        case = selected_cases[key]
        if dataset == "base":
            from .ragas_quality import DB
            if not DB.is_file():
                raise ValueError("Эталон отсутствует.")
            with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as db:
                row = db.execute("SELECT reference,status FROM quality_labels WHERE id=?", (key,)).fetchone()
            if not row:
                raise ValueError("Эталон отсутствует.")
            case = dict(case, reference=row[0], reference_status=row[1])
        return case

    class Handler(BaseHTTPRequestHandler):
        def respond(self, payload, status=200, content_type="application/json"):
            raw = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            url = urlsplit(self.path)
            asset = ASSETS.get(url.path)
            if asset:
                filename, content_type = asset
                self.respond((STATIC / filename).read_bytes(), content_type=content_type)
            elif url.path == "/api/generation/model-comparison":
                from .model_comparison import compare_models
                dataset = parse_qs(url.query).get("dataset", ["multi_ro"])[0]
                selected = ragas_sets.get(dataset, (None, None, None))[1]
                if selected is None:
                    self.respond({"error": "Набор не найден."}, 400)
                    return
                try:
                    self.respond(compare_models(selected.database.path))
                except (sqlite3.Error, OSError, ValueError):
                    self.respond({"error": "Не удалось прочитать сохранённые оценки."}, 503)
            elif url.path == "/api/statistics-traces":
                params = parse_qs(url.query)
                qid = params.get("id", [""])[0]
                if not statistics or qid not in cases:
                    self.respond({"error": "Вопрос не найден."}, 400)
                    return
                try:
                    with database.connect() as db:
                        settings = params.get("settings", [None])[0]
                        if settings is None:
                            rows = db.execute("""SELECT payload, updated_at FROM search_statistics_traces
                                WHERE question_id=? ORDER BY updated_at DESC""", (qid,)).fetchall()
                        else:
                            rows = db.execute("""SELECT payload, updated_at FROM search_statistics_traces
                                WHERE question_id=? AND settings=?""", (qid, settings)).fetchall()
                    self.respond({"question_id": qid, "expected_chunks": cases[qid]["expected_chunks"], "traces": [
                        {"updated_at": updated, **json.loads(payload)} for payload, updated in rows]})
                except sqlite3.Error:
                    self.respond({"error": "Не удалось прочитать трассы SQLite."}, 500)
            elif url.path == "/api/noise":
                variant = parse_qs(url.query).get("variant", ["base"])[0]
                if variant not in noise_rows:
                    self.respond({"error": "Неизвестный набор"}, 400)
                    return
                self.respond(list(noise_rows[variant].values()))
            elif url.path == "/api/shared-context":
                from .retriever_config import snapshot
                params = parse_qs(url.query)
                try:
                    dataset = params.get("dataset", ["base"])[0]
                    config, selected, search, ranker = shared_resources(dataset, json.loads(params["config"][0]))
                    case = shared_case(selected, params["id"][0], dataset)
                    _, hits = snapshot(case, search, ranker, config, online=False)
                    self.respond(dict(question=case["question"], reference=case.get("reference"),
                                      status=case.get("reference_status"),
                                      contexts=[h["chunk"]["embedding_text"] for h in hits or []]))
                except (ValueError, TypeError, KeyError, sqlite3.Error, OSError):
                    self.respond({"error": "Не удалось прочитать снимок Retriever."}, 400)
            elif url.path == "/api/ragas-context":
                from .ragas_quality import saved_contexts
                params = parse_qs(url.query)
                try:
                    requested_dataset = params.get("dataset", ["base"])[0]
                    selected_cases, selected_search, _ = ragas_sets.get(requested_dataset, (None, None, None))
                    self.respond(saved_contexts(params.get("id", [""])[0],
                        "multi" if requested_dataset in ragas_sets else requested_dataset,
                        selected_cases, selected_search,
                        preprocessing=params.get("preprocessing", ["experimental"])[0],
                        reranker_name=params.get("reranker", ["bge"])[0],
                        pipeline=params.get("pipeline", ["standard"])[0],
                        strategy=params.get("strategy", ["paragraph"])[0],
                        base_search=searches[COHERE_MODEL][1536], base_cases=cases))
                except ValueError as exc:
                    self.respond({"error": str(exc)}, 400)
                except (sqlite3.Error, OSError):
                    self.respond({"error": "Не удалось прочитать сохранённую выдачу."}, 503)
            elif url.path == "/api/ragas-retriever":
                from .ragas_quality import list_questions
                try:
                    requested_dataset = parse_qs(url.query).get("dataset", ["base"])[0]
                    selected_cases = ragas_sets.get(requested_dataset, (None, None, None))[0]
                    questions = list_questions("multi" if requested_dataset in ragas_sets else requested_dataset, selected_cases)
                    gold_cases = selected_cases if requested_dataset in ragas_sets else cases if requested_dataset == "base" else {}
                    self.respond([dict(q, gold_strategies=[s for s, chunks in
                                  gold_cases.get(q["id"], {}).get("expected_chunks", {}).items() if chunks])
                                  for q in questions])
                except ValueError as exc:
                    self.respond({"error": str(exc)}, 400)
                except (sqlite3.Error, OSError):
                    self.respond({"error": "Снимок выдачи не найден."}, 503)
            elif url.path == "/api/cases":
                self.respond({
                    "cases": catalog, "has_employee": has_employee,
                    "rrf_values": DEFAULT_RRF_VALUES,
                    "default_rrf_k": DEFAULT_RRF_K,
                    "collections": model_collections[default_model],
                    "strategies": sorted(supported_strategies),
                    "model_collections": model_collections,
                    "dimension_collections": collections,
                    "default_dimensions": {model: MODELS[model].dimensions for model in collections},
                    "default_model": default_model,
                    "model_providers": {model: MODELS[model].provider for model in collections},
                })
            elif url.path.startswith("/api/cases/") and url.path.split("/")[-1] in cases:
                method = parse_qs(url.query).get("method", [""])[0]
                if method in STANZA_METHODS:
                    from vector_store.stanza_romanian import stanza_lemma_text

                    normalize_chunk = stanza_lemma_text
                    normalize_question = partial(lemmas, database, url.path.split("/")[-1])
                    normalization_label = "Stanza"
                else:
                    from vector_store.romanian import normalized_ro_text

                    normalize_chunk = normalize_question = normalized_ro_text
                    normalization_label = "Simplemma"

                case = cases[url.path.split("/")[-1]]
                expected_chunks = {
                    strategy: [
                        {**chunk, "normalized_text": normalize_chunk(chunk["text"])}
                        for chunk in chunks
                    ]
                    for strategy, chunks in case["expected_chunks"].items()
                }
                self.respond({
                    **case,
                    "normalized_question": normalize_question(case["question"]),
                    "normalization_label": normalization_label,
                    "expected_chunks": expected_chunks,
                })
            else:
                self.respond({"error": "Маршрут не найден."}, 404)

        def do_POST(self):
            if self.path not in ("/api/ragas-retriever", "/api/generation", "/api/generation/factual-trace", "/api/search", "/api/rrf", "/api/prepare-batch", "/api/reload-aws", "/api/statistics", "/api/unload-reranker", "/api/route", "/api/noise"):
                self.respond({"error": "Маршрут не найден."}, 404)
                return
            if self.headers.get_content_type() != "application/json":
                self.respond({"error": "Ожидается JSON."}, 415)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError
                request = json.loads(self.rfile.read(length))
                if self.path == "/api/ragas-retriever":
                    from .ragas_quality import evaluate
                    if "retriever_config" in request:
                        from .retriever_config import evaluate_shared
                        dataset = request.get("dataset", "base")
                        config, selected, search, ranker = shared_resources(dataset, request["retriever_config"])
                        case = shared_case(selected, request["id"], dataset)
                        self.respond(evaluate_shared(case, search, ranker, config, request["metrics"],
                                                     online=request.get("online") is True))
                        return
                    reranker_name = request.get("reranker", "bge")
                    requested_dataset = request.get("dataset", "base")
                    selected_cases, selected_search, selected_ranker = ragas_sets.get(requested_dataset, (None, None, None))
                    self.respond(evaluate(request["id"], request["k"], request["metrics"],
                                          online=request.get("online") is True,
                                          dataset="multi" if requested_dataset in ragas_sets else requested_dataset,
                                          cases=selected_cases, search=selected_search,
                                          reranker={"cohere": cohere_reranker, "amazon": amazon_reranker, "qwen": qwen_reranker, "llm": llm_reranker}.get(reranker_name, selected_ranker),
                                          preprocessing=request.get("preprocessing", "experimental"),
                                          base_search=searches[COHERE_MODEL][1536],
                                          base_reranker={"cohere": cohere_reranker, "amazon": amazon_reranker, "qwen": qwen_reranker, "llm": llm_reranker}.get(reranker_name, reranker),
                                          base_cases=cases, reranker_name=reranker_name,
                                          pipeline=request.get("pipeline", "standard"),
                                          strategy=request.get("strategy", "paragraph")))
                    return
                if self.path in ("/api/generation", "/api/generation/factual-trace"):
                    from .generation_eval import evaluate_generation
                    key = request["id"]
                    source = request["source"]
                    requested_dataset = request.get("dataset", "multi_ro")
                    shared = request.get("retriever_config") if source == "v2" else None
                    if shared is not None:
                        config, selected_cases, selected_search, selected_ranker = shared_resources(requested_dataset, shared)
                        case = shared_case(selected_cases, key, requested_dataset)
                    else:
                        config = None
                    if shared is not None:
                        pass
                    elif source in ("v2", "gold") and requested_dataset != "base":
                        selected_cases, selected_search, selected_ranker = ragas_sets.get(requested_dataset, (None, None, None))
                    elif source != "v2" or requested_dataset == "base":
                        selected_cases, selected_search, selected_ranker = cases, searches[COHERE_MODEL][1536], reranker
                    else:
                        raise ValueError
                    if not database or not selected_cases or key not in selected_cases or source not in ("gold", "retrieved", "v2"):
                        self.respond({"error": "Вопрос или набор данных недоступен для Generation."}, 400)
                        return
                    options = dict(strategy=config.strategy if config else request.get("strategy", "paragraph"),
                                   reranker_name=config.reranker if config else request.get("reranker", "bge"),
                                   k=config.top_k if config else request.get("k", 10), retriever_config=config,
                                   generator_model=request.get("generator_model"), judge_model=request.get("judge_model"),
                                   prompt_variant=request.get("prompt_variant", "standard"),
                                   base_reference=source != "v2" or requested_dataset == "base")
                    if self.path == "/api/generation/factual-trace":
                        from .factual_trace import factual_trace
                        self.respond(factual_trace(case if shared is not None else selected_cases[key], source, selected_search, selected_ranker,
                                                   judge=request.get("judge"), online=request.get("online") is True,
                                                   **options))
                        return
                    result = evaluate_generation(case if shared is not None else selected_cases[key], source, selected_search,
                                                 selected_ranker, online=request.get("online") is True,
                                                 generate_only=request.get("generate_only") is True,
                                                 **options)
                    self.respond(result)
                    return
                if self.path in ("/api/route", "/api/noise"):
                    ids = request["ids"]
                    if (not database or not isinstance(ids, list) or not 1 <= len(ids) <= 20
                            or any(not isinstance(key, str) for key in ids)):
                        raise ValueError
                    if self.path == "/api/noise":
                        rows = noise_rows[request.get("variant", "base")]
                        if any(key not in rows for key in ids):
                            raise ValueError
                        mode = request["mode"]
                        if mode not in NOISE_MODES:
                            raise ValueError
                        try:
                            self.respond(evaluate(cases, rows, ids, mode, searches[COHERE_MODEL][1536],
                                                  statistics, reranker, grade,
                                                  cache_only=request.get("online") is not True))
                        except (RouterError, QueryExpansionError, RerankError) as exc:
                            self.respond({"error": str(exc)}, 502)
                        except Exception as exc:
                            self.respond({"error": f"Ошибка эксперимента ({type(exc).__name__}). Проверьте Qdrant, Stanza, Bedrock и OpenAI."}, 502)
                        return
                    if any(key not in cases for key in ids):
                        raise ValueError
                    try:
                        self.respond(route_batch(database, {key: cases[key]["question"] for key in ids}))
                    except RouterError as exc:
                        self.respond({"error": str(exc)}, 502)
                    return
                if self.path == "/api/unload-reranker":
                    if reranker:
                        reranker.unload()
                    if qwen_reranker:
                        qwen_reranker.unload()
                    self.respond({"ok": True})
                    return
                if self.path == "/api/reload-aws":
                    try:
                        reload_aws(searches)
                        with _client_lock:
                            for _, selected_search, _ in ragas_sets.values():
                                selected_search._client = None
                    except (ValueError, OSError):
                        self.respond({"error": "Проверьте BEDROCK_KEY в .env."}, 400)
                        return
                    self.respond({"ok": True})
                    return
                if self.path == "/api/prepare-batch":
                    ids = request["ids"]
                    method = request["method"]
                    model = request["embedding_model"]
                    dimensions = request["dimensions"]
                    if (not isinstance(ids, list) or not 1 <= len(ids) <= 20
                            or any(not isinstance(item, str) or item not in cases for item in ids)
                            or method not in (*HYBRID_METHODS, "semantic", *STANZA_METHODS) or model not in searches
                            or type(dimensions) is not int or dimensions not in searches[model]):
                        raise ValueError
                    search = searches[model][dimensions]
                    try:
                        search.prepare_batch(cases, ids, method)
                    except Exception as exc:
                        logging.warning("Batch embedding preparation failed (%s)", type(exc).__name__)
                        self.respond({"error": "Не удалось подготовить пакет эмбеддингов."}, 502)
                        return
                    self.respond({"prepared": len(ids)})
                    return
                if self.path != "/api/statistics":
                    case = cases[request["id"]]
                strategy, method = request["strategy"], request["method"]
                model = request.get("embedding_model", default_model)
                if strategy not in STRATEGIES or method not in METHODS or model not in searches:
                    raise ValueError
                dimensions = request.get("dimensions", MODELS[model].dimensions)
                if type(dimensions) is not int or dimensions not in searches[model]:
                    raise ValueError
                if strategy not in collections[model][dimensions]:
                    raise ValueError("Модель embeddings недоступна для выбранной стратегии")
                collection = collections[model][dimensions][strategy]
                rrf_values = None
                rrf_k = request.get("rrf_k", DEFAULT_RRF_K)
                if "rrf_k" in request and (
                    self.path not in ("/api/search", "/api/statistics") or method not in HYBRID_METHODS
                    or type(rrf_k) is not int or not 0 <= rrf_k <= 10_000
                ):
                    raise ValueError
                depth = request.get("rerank_candidates", 0)
                pipeline = request.get("pipeline", "standard")
                rerank_mode = request.get("rerank_mode", "llm")
                if rerank_mode not in ("off", "on", "llm", "oracle"):
                    raise ValueError
                if pipeline not in ("standard", "decomposed", "agentic", "agentic_hyde"):
                    raise ValueError
                if pipeline in ("agentic", "agentic_hyde") and rerank_mode == "oracle":
                    raise ValueError
                if pipeline in ("decomposed", "agentic", "agentic_hyde") and (self.path not in ("/api/search", "/api/statistics")
                        or method not in ("hybrid_stanza_llm", "semantic", "bm25", "bm25_stanza_llm")):
                    raise ValueError
                reranker_name = request.get("reranker", "bge")
                if reranker_name not in ("bge", "cohere", "amazon", "qwen", "llm"):
                    raise ValueError
                selected_reranker = {"bge": reranker, "cohere": cohere_reranker, "amazon": amazon_reranker, "qwen": qwen_reranker, "llm": llm_reranker}[reranker_name]
                if type(depth) is not int or depth not in (0, 10, 20, 30, 50):
                    raise ValueError
                if depth and (not reranker or self.path == "/api/rrf"):
                    raise ValueError
                cache_key = None
                if statistics and (self.path == "/api/statistics" or request.get("metrics_only") is True):
                    cache_key = statistics.key(
                        searches[model][dimensions].qdrant_url, collection, strategy, method, model,
                        dimensions, rrf_k if method in HYBRID_METHODS else None, depth,
                        reranker_version=selected_reranker.version if selected_reranker else None,
                    )
                    if pipeline in ("decomposed", "agentic", "agentic_hyde"):
                        from .ragas_quality import retrieval_config, snapshot_fingerprint
                        config = retrieval_config(searches[model][dimensions], reranker_name, pipeline, strategy)
                        version = snapshot_fingerprint("", config, "experimental")
                        cache_key = json.dumps(dict(json.loads(cache_key), pipeline=pipeline, pipeline_version=version,
                                                    rerank_mode=rerank_mode), sort_keys=True)
                        if pipeline in ("agentic", "agentic_hyde"):
                            from .agentic import _PLAN_PROMPT, _PROMPT
                            from .router import router_model
                            from hashlib import sha256
                            cache_key = json.dumps(dict(json.loads(cache_key), agent_version=sha256(
                                (_PROMPT + _PLAN_PROMPT + ":rerank20-branch-top5-global-v8").encode()).hexdigest(),
                                agent_model=router_model()), sort_keys=True)
                if self.path == "/api/statistics":
                    if not cache_key:
                        raise ValueError
                    cached, source = statistics.read(cache_key, require_trace=request.get("require_trace") is True)
                    self.respond({"results": cached, "source": source, "cache_key": cache_key})
                    return
                if self.path == "/api/rrf":
                    values = request.get("rrf_values", list(DEFAULT_RRF_VALUES))
                    if (method not in HYBRID_METHODS or not isinstance(values, list)
                            or not 1 <= len(values) <= 20
                            or any(type(k) is not int or not 0 <= k <= 10_000 for k in values)):
                        raise ValueError
                    rrf_values = sorted(set(values))
            except sqlite3.Error:
                self.respond({"error": "Не удалось прочитать статистику SQLite."}, 500)
                return
            except (ValueError, TypeError, KeyError):
                self.respond({"error": "Некорректный вопрос, стратегия, метод поиска или параметры эмбеддингов/RRF."}, 400)
                return

            try:
                search = searches[model][dimensions]
                expansion_result = {}
                trace = {} if request.get("metrics_only") is True and cache_key else None
                options = {"expansion_result": expansion_result} if method in STANZA_METHODS else {}
                options["question_id"] = case["id"]
                if rrf_values is None:
                    if pipeline in ("decomposed", "agentic", "agentic_hyde"):
                        from .decomposition import rrf_merge, plan_batch, rank_parts
                        if pipeline in ("agentic", "agentic_hyde"):
                            from .agentic import plan_batch as agent_plan
                            plan = agent_plan(database, {case["id"]: case["question"]})[case["id"]]
                        else:
                            plan = plan_batch(database, {case["id"]: case["question"]}, normalize=True,
                                              cache_only=False, romanian=True)[case["id"]]
                        branches = [] if trace is not None else None
                        def search_parts(parts):
                            start = len(branches) if branches is not None else 0
                            from .agentic import RERANK_DEPTH
                            rankings = rank_parts(parts, search, case["id"], selected_reranker,
                                              RERANK_DEPTH if pipeline in ("agentic", "agentic_hyde") else 10,
                                              bm25_preprocessing="experimental", strategy=strategy, method=method,
                                              rerank_mode=rerank_mode,
                                              candidate_limit=max(depth or 20, RERANK_DEPTH) if pipeline in ("agentic", "agentic_hyde") else depth or 20,
                                              oracle_kind=case["kind"], rrf_k=rrf_k, traces=branches,
                                              hyde=pipeline == "agentic_hyde")
                            if pipeline in ("agentic", "agentic_hyde") and branches is not None:
                                for branch in branches[start:]:
                                    branch["attempt"] = "retry" if start else "initial"
                            return rankings
                        if pipeline in ("agentic", "agentic_hyde"):
                            from .agentic import run
                            agent = run(plan["subqueries"], search_parts, original_question=case["question"])
                            hits = agent["hits"]
                        else:
                            rankings = search_parts(plan["subqueries"])
                            hits = rrf_merge(rankings, limit=LIMIT, rrf_k=rrf_k)
                        if trace is not None:
                            trace.update(plan=plan, branches=branches, final=hits,
                                         merge=({"method": "balanced", "per_branch": 5} if pipeline in ("agentic", "agentic_hyde")
                                                else {"method": "rrf", "rrf_k": rrf_k}))
                            if pipeline in ("agentic", "agentic_hyde"):
                                trace.update(agent_initial=agent["initial"], agent_final=agent["final"],
                                             agent_context_status=agent["context_status"],
                                             agent_coverage=agent["coverage"],
                                             retried_branches=agent["retried_branches"],
                                             final_retry_branches=agent["final_retry_branches"],
                                             query_history=agent["query_history"])
                    else:
                        if depth:
                            options["limit"] = depth
                        if trace is not None:
                            options["trace"] = trace
                        hits = search(case["question"], strategy, method, rrf_k=rrf_k, **options)
                        if depth:
                            hits = selected_reranker.rank(case["question"], hits, LIMIT)
                        if trace is not None:
                            trace["final"] = hits
                            trace["reranker_applied"] = bool(depth)
                else:
                    sweeps = search(case["question"], strategy, method, rrf_values=rrf_values, **options)
            except (RouterError, QueryExpansionError, RerankError) as exc:
                self.respond({"error": str(exc)}, 502)
                return
            except MissingCollection:
                self.respond({"error": f"Коллекция {collection} для {model} ({dimensions}) отсутствует в Qdrant."}, 503)
                return
            except StanzaIndexUnavailable:
                self.respond({"error": f"В {collection} нет индекса Stanza. Выполните "
                              f"python -m indexing.stanza_bm25 --collection {collection}."}, 503)
                return
            except ImportError:
                self.respond({"error": "Не установлены зависимости проекта. Установите requirements.txt."}, 503)
                return
            except Exception as exc:
                logging.error("Retriever search failed (%s)", type(exc).__name__)
                provider = MODELS[model].provider
                self.respond({
                    "error": f"Поиск недоступен. Проверьте Qdrant, индекс BM25 и настройки {provider} ({type(exc).__name__}).",
                }, 502)
                return
            if rrf_values is not None:
                self.respond({
                    "hits_at_5": {k: grade(case, strategy, hits)["hit"] for k, hits in sweeps.items()},
                    **expansion_result,
                })
                return
            metrics = grade(case, strategy, hits)
            if request.get("metrics_only") is True:
                if cache_key:
                    try:
                        trace.update(question_id=case["id"], question=case["question"],
                                     settings=json.loads(cache_key), metrics=metrics)
                        statistics.save(cache_key, case["id"], metrics, trace)
                    except sqlite3.Error:
                        self.respond({"error": "Не удалось сохранить статистику в SQLite."}, 500)
                        return
                self.respond({"metrics": metrics, "cache_key": cache_key})
                return
            if method in STANZA_METHODS:
                from vector_store.stanza_romanian import stanza_lemma_text

                try:
                    for hit in hits:
                        hit["normalized_text"] = stanza_lemma_text(hit["chunk"]["embedding_text"])
                except Exception as exc:
                    logging.warning("Stanza display failed for %s/%s (%s)", case["id"], strategy, type(exc).__name__)
            self.respond({
                "hits": hits,
                "metrics": metrics,
                "embedding_model": model,
                "dimensions": dimensions,
                "collection": collection,
                **({"agent": {"initial": agent["initial"], "final": agent["final"],
                               "context_status": agent["context_status"],
                               "coverage": agent["coverage"], "coverage_history": agent["coverage_history"],
                               "retried_branches": agent["retried_branches"],
                               "final_retry_branches": agent["final_retry_branches"],
                               "query_history": agent["query_history"]}} if pipeline in ("agentic", "agentic_hyde") else {}),
                **expansion_result,
                **({"rrf_k": rrf_k} if method in HYBRID_METHODS else {}),
            })

    return Handler


def main():
    try:
        from dotenv import load_dotenv
    except ImportError:
        pass
    else:
        load_dotenv()

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--noise-variant", choices=VARIANTS, default="base")
    cli.add_argument("--noise-modes", nargs="+", choices=NOISE_MODES, default=BASE_MODES)
    cli.add_argument("--noise-online", action="store_true", help="Allow paid API calls for --noise-test")
    cli.add_argument("--noise-test", type=int, metavar="N", help="Compare three query variants for N questions")
    cli.add_argument("--port", type=int, default=8090)
    cli.add_argument("--prepare", choices=METHODS, help="Prepare all questions and exit without Qdrant")
    cli.add_argument("--dimensions", type=int, help="Embedding dimensions for --prepare")
    cli.add_argument("--database", type=Path, default=DEFAULT_DB)
    cli.add_argument("--cases", type=Path, help="Replace the database dataset from JSONL")
    cli.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    cli.add_argument("--embedding-model", choices=MODELS, default=COHERE_MODEL)
    cli.add_argument("--aws-region", help="AWS region for Amazon Bedrock")
    for strategy in STRATEGIES:
        option = strategy.replace("_", "-")
        cli.add_argument(f"--{option}-collection", help="Collection for the default embedding model")
        for settings in MODELS.values():
            cli.add_argument(f"--{option}-{settings.option_suffix}-collection")
    args = cli.parse_args()
    try:
        database = QuestionDB(args.database)
        cases = database.load(args.cases)
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        cli.error(f"Не удалось загрузить набор: {exc}")
    if not cases:
        cli.error("Набор вопросов пуст.")
    available_strategies = [
        strategy for strategy in STRATEGIES
        if all(strategy in case["expected_chunks"] for case in cases.values())
    ]
    if not available_strategies:
        cli.error("В эталоне нет стратегии с разметкой для всех вопросов.")
    if "semantic" not in available_strategies:
        available_strategies.append("semantic")
    collections = {}
    for model, settings in MODELS.items():
        default_collections = {}
        for strategy in available_strategies:
            # Semantic chunking uses a local model only to find chunk boundaries.
            # Retrieval embeddings can still use any configured embedding model.
            if model == LOCAL_E5_MODEL and strategy != "semantic":
                continue
            if strategy == "semantic_080" and model != COHERE_MODEL:
                continue
            stem = COLLECTION_STEMS[strategy]
            default_override = getattr(args, f"{strategy}_collection") if model == args.embedding_model else None
            model_override = getattr(args, f"{strategy}_{settings.option_suffix}_collection")
            default_collections[strategy] = model_override or default_override or f"{stem}_{settings.collection_suffix}"
        collections[model] = {settings.dimensions: default_collections}
        for size in settings.alternate_dimensions:
            collections[model][size] = {
                strategy: f"{name}_d{size}" for strategy, name in default_collections.items()
                if strategy != "semantic_080"
            }
    def make_searches(db):
        return {
            model: {
                size: Search(args.qdrant_url, names, model, args.aws_region, dimensions=size, database=db)
                for size, names in variants.items()
            }
            for model, variants in collections.items()
        }

    searches = make_searches(database)
    if args.noise_test is not None:
        rows = dataset(cases, args.noise_variant)
        if not 1 <= args.noise_test <= len(rows):
            cli.error("Укажите число вопросов в пределах набора")
        stats, reranker = StatisticsCache(database, cases), LocalReranker(database)
        ids = list(rows)[:args.noise_test]
        for mode in args.noise_modes:
            metrics = []
            for i in range(0, len(ids), 10):
                batch = evaluate(cases, rows, ids[i:i+10], mode, searches[COHERE_MODEL][1536], stats, reranker, grade,
                                 cache_only=not args.noise_online)
                for key, row in batch.items():
                    if "error" in row:
                        print(mode, key, row["error"], flush=True)
                    else:
                        metrics.append(row["metrics"])
                if not metrics:
                    continue
                print(mode, len(metrics), "Hit@5", sum(m["hit"] for m in metrics)/len(metrics),
                      "MRR@5", sum(m["reciprocal_rank"] for m in metrics)/len(metrics),
                      "Complete@5", sum(m["complete"] for m in metrics)/len(metrics), flush=True)
            if len(metrics) < len(ids):
                print(mode, "Нет в кеше", len(ids) - len(metrics))
        return
    if args.prepare:
        size = args.dimensions if args.dimensions is not None else MODELS[args.embedding_model].dimensions
        if size not in searches[args.embedding_model]:
            cli.error("Неподдерживаемая размерность для выбранной модели.")
        search = searches[args.embedding_model][size]
        ids = list(cases)
        for start in range(0, len(ids), 20):
            batch = ids[start:start + 20]
            search.prepare_batch(cases, batch, args.prepare)
            print(f"Подготовлено {start + len(batch)}/{len(ids)}", flush=True)
        return
    if args.dimensions is not None:
        cli.error("--dimensions используется только с --prepare")
    employee_source = Path("eval/employee_noisy.jsonl")
    has_employee = employee_source.is_file() and args.database == DEFAULT_DB and args.cases is None
    handler = create_handler(cases, collections, searches, args.embedding_model, database, has_employee=has_employee)
    if has_employee:
        employee_db = QuestionDB(Path("data/employee_questions.sqlite3"))
        employee_cases = employee_db.load(employee_source)
        employee = create_handler(employee_cases, collections, make_searches(employee_db),
                                  args.embedding_model, employee_db)

        multi_db = QuestionDB(Path("data/multi_evidence_pilot.sqlite3"))
        multi_cases = multi_db.load()
        multi = create_handler(multi_cases, collections, make_searches(multi_db),
                               args.embedding_model, multi_db)
        multi_ro_db = QuestionDB(Path("data/multi_evidence_pilot_ro.sqlite3"))
        multi_ro_cases = multi_ro_db.load(Path("eval/multi_evidence/pilot_ro.jsonl"))
        multi_ro = create_handler(multi_ro_cases, collections, make_searches(multi_ro_db),
                                  args.embedding_model, multi_ro_db)

        class DatasetHandler(handler):
            def dispatch_dataset(self, method):
                path = urlsplit(self.path).path
                if path == "/multi_ro" or path.startswith("/multi_ro/"):
                    self.path = dataset_path(self.path, "/multi_ro")
                    return getattr(multi_ro, method)(self)
                if path == "/multi" or path.startswith("/multi/"):
                    self.path = dataset_path(self.path, "/multi")
                    return getattr(multi, method)(self)
                if path == "/employee" or path.startswith("/employee/"):
                    self.path = self.path[len("/employee"):]
                    if not self.path.startswith("/"):
                        self.path = "/" + self.path
                    return getattr(employee, method)(self)
                return getattr(super(), method)()

            def do_GET(self):
                return self.dispatch_dataset("do_GET")

            def do_POST(self):
                return self.dispatch_dataset("do_POST")

        handler = DatasetHandler
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as exc:
        cli.exit(1, f"Не удалось открыть порт {args.port}: {exc}\n")
    with server:
        print(f"Retriever Eval: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    import sys
    if (os.getenv("RETRIEVER_EVAL_CHILD") != "1"
            and not any(arg == "--prepare" or arg.startswith("--prepare=")
                        or arg == "--noise-test" or arg.startswith("--noise-test=")
                        for arg in sys.argv[1:])):
        from .reloader import supervise
        raise SystemExit(supervise())
    main()
