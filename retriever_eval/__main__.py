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

from embedding.providers import COHERE_MODEL, DEFAULT_MODEL, MODELS, TITAN_MODEL, create_embeddings
from retrieval.hybrid import DEFAULT_RRF_K
from .database import DEFAULT_DB, QuestionDB
from .query_expansion import QueryExpansionError, expand_question


STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/app.css": ("app.css", "text/css"),
}
HYBRID_METHODS = ("hybrid", "hybrid_romanian", "hybrid_llm_expanded", "hybrid_stanza_llm")
LEXICAL_METHODS = ("bm25", "bm25_romanian", "bm25_llm_expanded", "bm25_stanza_llm")
STANZA_METHODS = ("bm25_stanza_llm", "hybrid_stanza_llm")
EXPANDED_METHODS = ("bm25_llm_expanded", "hybrid_llm_expanded", *STANZA_METHODS)
METHODS = (*HYBRID_METHODS, "semantic", *LEXICAL_METHODS)
DEFAULT_RRF_VALUES = (0, 1, 5, 10, 20, 40, 60, 100, 200)
COLLECTION_STEMS = {
    "paragraph": "chunks",
    "section": "chunks_section_cross_page",
    "section_with_parent": "chunks_section_with_parent",
    "sliding_window": "chunks_sliding_window",
}
STRATEGIES = tuple(COLLECTION_STEMS)
PRIMARY_LIMIT = 5
LIMIT = 10


def lemmas(database, question_id, text):
    from vector_store.stanza_romanian import stanza_lemma_text

    if database is None:
        return stanza_lemma_text(text)
    version = os.getenv("STANZA_CACHE_VERSION", "ro-v1")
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
    first_rank = None
    for rank, hit in enumerate(hits, 1):
        chunk = hit["chunk"]
        covered = expected.get(chunk["id"], [])
        if not covered and evidence_matches(case, chunk):
            covered = sorted(required)
        if covered:
            first_rank = first_rank or rank
            if rank <= PRIMARY_LIMIT:
                found.update(covered)
        hit["evidence_ids"] = covered
    hit_at_5 = first_rank is not None and first_rank <= PRIMARY_LIMIT
    return {
        "hit": hit_at_5,
        "hit_at_10": first_rank is not None and first_rank <= LIMIT,
        "first_rank": first_rank,
        "reciprocal_rank": 1 / first_rank if hit_at_5 else 0,
        "complete": found == required,
        "missing_evidence_ids": sorted(required - found),
    }


class MissingCollection(Exception):
    pass


class RomanianIndexUnavailable(Exception):
    pass


class StanzaIndexUnavailable(Exception):
    pass


_client_lock = Lock()


def reload_aws(searches):
    from dotenv import dotenv_values

    values = dotenv_values(Path.cwd() / ".env", interpolate=False)
    token = values.get("AWS_BEARER_TOKEN_BEDROCK")
    if not token or not token.strip():
        raise ValueError("Missing Bedrock token")
    with _client_lock:
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = token.strip()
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
        with ThreadPoolExecutor(max_workers=20) as pool:
            prepared = pool.map(lambda key: self.prepare(key, cases[key]["question"], method), ids)
            questions = [text for text, _ in prepared]
        if method not in LEXICAL_METHODS:
            self.prefetch_embeddings(questions, ids)

    def prepare(self, question_id, question, method):
        if method not in EXPANDED_METHODS:
            return question, None
        stanza = method in STANZA_METHODS
        expanded = expand_question(question, lemma_mode=stanza, database=self.database,
                                   question_id=question_id)
        return expanded, lemmas(self.database, question_id, expanded) if stanza else None

    def _embedding_client(self):
        with _client_lock:
            if self._client is None:
                self._client = create_embeddings(
                    self.embedding_model, dimensions=self.dimensions, aws_region=self.aws_region,
                    openai_options={"request_timeout": 30, "max_retries": 0},
                )
            return self._client

    def __call__(self, question, strategy, method, *, rrf_values=None, rrf_k=DEFAULT_RRF_K,
                 expansion_result=None, question_id=None):
        from qdrant_client import QdrantClient

        from retrieval import hybrid_search
        from retrieval.hybrid import fuse_rrf, hybrid_candidates
        from vector_store.qdrant import MissingRomanianIndex, MissingStanzaIndex, QdrantVectorStore

        client = QdrantClient(url=self.qdrant_url, timeout=10)
        try:
            collection = self.collections[strategy]
            if not client.collection_exists(collection):
                raise MissingCollection(collection)
            store = QdrantVectorStore(client, collection)
            model = self
            if self.database:
                model = SimpleNamespace(embed_query=partial(self.embed_query, question_id=question_id))
            retrieval_question = question
            keyword_search = store.search_keywords
            if method in ("bm25_romanian", "hybrid_romanian"):
                keyword_search = store.search_romanian_keywords
            elif method in EXPANDED_METHODS:
                retrieval_question, normalized = self.prepare(question_id, question, method)
                if expansion_result is not None:
                    expansion_result["expanded_question"] = retrieval_question
                    if normalized is not None:
                        expansion_result["normalized_question"] = normalized
                if normalized is None:
                    keyword_search = store.search_romanian_keywords
                else:
                    def keyword_search(text, *, limit):
                        return store.search_stanza_keywords(normalized, limit=limit, prepared=True)
            if rrf_values is not None:
                candidates = hybrid_candidates(retrieval_question, model, store, keyword_search)
                return {
                    k: [asdict(hit) for hit in fuse_rrf(*candidates, limit=PRIMARY_LIMIT, rrf_k=k)]
                    for k in rrf_values
                }
            if method in LEXICAL_METHODS:
                chunks = keyword_search(retrieval_question, limit=LIMIT)
                return [{"chunk": asdict(chunk), "score": None} for chunk in chunks]
            if method == "semantic":
                hits = store.search(model.embed_query(question), limit=LIMIT)
            else:
                hits = hybrid_search(retrieval_question, model, store, keyword_search, limit=LIMIT, rrf_k=rrf_k)
            return [asdict(hit) for hit in hits]
        except MissingRomanianIndex as exc:
            raise RomanianIndexUnavailable(collection) from exc
        except MissingStanzaIndex as exc:
            raise StanzaIndexUnavailable(collection) from exc
        finally:
            client.close()


def create_handler(cases, collections, searches, default_model, database=None):
    model_collections = {model: variants[MODELS[model].dimensions] for model, variants in collections.items()}
    catalog = [
        {name: case[name] for name in ("id", "question", "language", "kind")}
        for case in cases.values()
    ]

    class Handler(BaseHTTPRequestHandler):
        def respond(self, payload, status=200, content_type="application/json"):
            raw = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            url = urlsplit(self.path)
            asset = ASSETS.get(url.path)
            if asset:
                filename, content_type = asset
                self.respond((STATIC / filename).read_bytes(), content_type=content_type)
            elif url.path == "/api/cases":
                self.respond({
                    "cases": catalog,
                    "rrf_values": DEFAULT_RRF_VALUES,
                    "default_rrf_k": DEFAULT_RRF_K,
                    "collections": model_collections[default_model],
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
            if self.path not in ("/api/search", "/api/rrf", "/api/prepare-batch", "/api/reload-aws"):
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
                if self.path == "/api/reload-aws":
                    try:
                        reload_aws(searches)
                    except (ValueError, OSError):
                        self.respond({"error": "Проверьте AWS_BEARER_TOKEN_BEDROCK в .env."}, 400)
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
                            or method not in (*HYBRID_METHODS, "semantic", *EXPANDED_METHODS) or model not in searches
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
                case = cases[request["id"]]
                strategy, method = request["strategy"], request["method"]
                model = request.get("embedding_model", default_model)
                if strategy not in STRATEGIES or method not in METHODS or model not in searches:
                    raise ValueError
                dimensions = request.get("dimensions", MODELS[model].dimensions)
                if type(dimensions) is not int or dimensions not in searches[model]:
                    raise ValueError
                collection = collections[model][dimensions][strategy]
                rrf_values = None
                rrf_k = request.get("rrf_k", DEFAULT_RRF_K)
                if "rrf_k" in request and (
                    self.path != "/api/search" or method not in HYBRID_METHODS
                    or type(rrf_k) is not int or not 0 <= rrf_k <= 10_000
                ):
                    raise ValueError
                if self.path == "/api/rrf":
                    values = request.get("rrf_values", list(DEFAULT_RRF_VALUES))
                    if (method not in HYBRID_METHODS or not isinstance(values, list)
                            or not 1 <= len(values) <= 20
                            or any(type(k) is not int or not 0 <= k <= 10_000 for k in values)):
                        raise ValueError
                    rrf_values = sorted(set(values))
            except (ValueError, TypeError, KeyError):
                self.respond({"error": "Некорректный вопрос, стратегия, метод поиска или параметры эмбеддингов/RRF."}, 400)
                return

            try:
                search = searches[model][dimensions]
                expansion_result = {}
                options = {"expansion_result": expansion_result} if method in EXPANDED_METHODS else {}
                options["question_id"] = case["id"]
                if rrf_values is None:
                    hits = search(case["question"], strategy, method, rrf_k=rrf_k, **options)
                else:
                    sweeps = search(case["question"], strategy, method, rrf_values=rrf_values, **options)
            except QueryExpansionError as exc:
                self.respond({"error": str(exc)}, 502)
                return
            except MissingCollection:
                self.respond({"error": f"Коллекция {collection} для {model} ({dimensions}) отсутствует в Qdrant."}, 503)
                return
            except RomanianIndexUnavailable:
                self.respond({"error": f"В {collection} нет индекса нормализации RO. Выполните "
                              f"python -m indexing.romanian_bm25 --collection {collection}."}, 503)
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
            normalization = {}
            if method in STANZA_METHODS:
                from vector_store.stanza_romanian import stanza_lemma_text

                for hit in hits:
                    hit["normalized_text"] = stanza_lemma_text(hit["chunk"]["embedding_text"])
            elif method in ("bm25_romanian", "hybrid_romanian", *EXPANDED_METHODS):
                from vector_store.romanian import normalized_ro_text

                normalization["normalized_question"] = normalized_ro_text(
                    expansion_result.get("expanded_question", case["question"])
                )
                for hit in hits:
                    hit["normalized_text"] = normalized_ro_text(hit["chunk"]["embedding_text"])
            self.respond({
                "hits": hits,
                "metrics": metrics,
                "embedding_model": model,
                "dimensions": dimensions,
                "collection": collection,
                **expansion_result,
                **normalization,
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
    cli.add_argument("--port", type=int, default=8090)
    cli.add_argument("--prepare", choices=METHODS, help="Prepare all questions and exit without Qdrant")
    cli.add_argument("--dimensions", type=int, help="Embedding dimensions for --prepare")
    cli.add_argument("--database", type=Path, default=DEFAULT_DB)
    cli.add_argument("--cases", type=Path, help="Replace the database dataset from JSONL")
    cli.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    cli.add_argument("--embedding-model", choices=MODELS, default=DEFAULT_MODEL)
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
    collections = {}
    for model, settings in MODELS.items():
        default_collections = {}
        for strategy in available_strategies:
            stem = COLLECTION_STEMS[strategy]
            default_override = getattr(args, f"{strategy}_collection") if model == args.embedding_model else None
            model_override = getattr(args, f"{strategy}_{settings.option_suffix}_collection")
            default_collections[strategy] = model_override or default_override or f"{stem}_{settings.collection_suffix}"
        collections[model] = {settings.dimensions: default_collections}
        for size in settings.alternate_dimensions:
            collections[model][size] = {
                strategy: f"{name}_d{size}" for strategy, name in default_collections.items()
            }
    searches = {
        model: {
            size: Search(args.qdrant_url, names, model, args.aws_region, dimensions=size, database=database)
            for size, names in variants.items()
        }
        for model, variants in collections.items()
    }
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
    handler = create_handler(cases, collections, searches, args.embedding_model, database)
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
    main()
