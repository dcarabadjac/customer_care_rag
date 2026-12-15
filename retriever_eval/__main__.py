"""Run the retriever evaluation interface on 127.0.0.1."""

import argparse
from dataclasses import asdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
from threading import Lock
import unicodedata

from embedding.providers import DEFAULT_MODEL, MODELS, create_embeddings

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/app.css": ("app.css", "text/css"),
}
METHODS = ("hybrid", "semantic", "bm25")
COLLECTION_STEMS = {
    "paragraph": "chunks",
    "section": "chunks_section_cross_page",
    "section_with_parent": "chunks_section_with_parent",
    "sliding_window": "chunks_sliding_window",
}
STRATEGIES = tuple(COLLECTION_STEMS)
PRIMARY_LIMIT = 5
LIMIT = 10


def load_cases(path):
    cases = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                case = json.loads(line)
                cases[case["id"]] = case
    return cases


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


class Search:
    def __init__(self, qdrant_url, collections, embedding_model, aws_region=None, *, dimensions=None):
        self.qdrant_url = qdrant_url
        self.collections = collections
        self.embedding_model = embedding_model
        self.dimensions = dimensions
        self.aws_region = aws_region
        self.embedding_lock = Lock()

    def embed_query(self, question):
        with self.embedding_lock:
            return self._embed_query(question)

    @lru_cache(maxsize=128)
    def _embed_query(self, question):
        return self._embedding_client().embed_query(question)

    @lru_cache(maxsize=len(MODELS) + sum(len(model.alternate_dimensions) for model in MODELS.values()))
    def _embedding_client(self):
        return create_embeddings(
            self.embedding_model, dimensions=self.dimensions, aws_region=self.aws_region,
            openai_options={"request_timeout": 30, "max_retries": 0},
        )

    def __call__(self, question, strategy, method):
        from qdrant_client import QdrantClient

        from retrieval import hybrid_search
        from vector_store.qdrant import QdrantVectorStore

        client = QdrantClient(url=self.qdrant_url, timeout=10)
        try:
            collection = self.collections[strategy]
            if not client.collection_exists(collection):
                raise MissingCollection(collection)
            store = QdrantVectorStore(client, collection)
            if method == "bm25":
                return [{"chunk": asdict(chunk), "score": None}
                        for chunk in store.search_keywords(question, limit=LIMIT)]
            if method == "semantic":
                hits = store.search(self.embed_query(question), limit=LIMIT)
            else:
                hits = hybrid_search(question, self, store, store.search_keywords, limit=LIMIT)
            return [asdict(hit) for hit in hits]
        finally:
            client.close()


def create_handler(cases, collections, searches, default_model):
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
            asset = ASSETS.get(self.path)
            if asset:
                filename, content_type = asset
                self.respond((STATIC / filename).read_bytes(), content_type=content_type)
            elif self.path == "/api/cases":
                self.respond({
                    "cases": catalog,
                    "collections": model_collections[default_model],
                    "model_collections": model_collections,
                    "dimension_collections": collections,
                    "default_dimensions": {model: MODELS[model].dimensions for model in collections},
                    "default_model": default_model,
                    "model_providers": {model: MODELS[model].provider for model in collections},
                })
            elif self.path.startswith("/api/cases/") and self.path.split("/")[-1] in cases:
                self.respond(cases[self.path.split("/")[-1]])
            else:
                self.respond({"error": "Маршрут не найден."}, 404)

        def do_POST(self):
            if self.path != "/api/search":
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
                case = cases[request["id"]]
                strategy, method = request["strategy"], request["method"]
                model = request.get("embedding_model", default_model)
                if strategy not in STRATEGIES or method not in METHODS or model not in searches:
                    raise ValueError
                dimensions = request.get("dimensions", MODELS[model].dimensions)
                if type(dimensions) is not int or dimensions not in searches[model]:
                    raise ValueError
                collection = collections[model][dimensions][strategy]
            except (ValueError, TypeError, KeyError):
                self.respond({"error": "Некорректный вопрос, стратегия, метод поиска, модель или размерность эмбеддингов."}, 400)
                return

            try:
                hits = searches[model][dimensions](case["question"], strategy, method)
            except MissingCollection:
                self.respond({"error": f"Коллекция {collection} для {model} ({dimensions}) отсутствует в Qdrant."}, 503)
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
            metrics = grade(case, strategy, hits)
            self.respond({
                "hits": hits,
                "metrics": metrics,
                "embedding_model": model,
                "dimensions": dimensions,
                "collection": collection,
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
    cli.add_argument("--cases", type=Path, default=Path("eval/retriever_questions.jsonl"))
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
        cases = load_cases(args.cases)
    except (OSError, ValueError, KeyError) as exc:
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
            size: Search(args.qdrant_url, names, model, args.aws_region, dimensions=size)
            for size, names in variants.items()
        }
        for model, variants in collections.items()
    }
    handler = create_handler(cases, collections, searches, args.embedding_model)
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
