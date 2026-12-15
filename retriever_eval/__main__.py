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
from urllib.parse import parse_qs, urlsplit

from embedding.providers import DEFAULT_MODEL, MODELS, create_embeddings
from retrieval.hybrid import DEFAULT_RRF_K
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


class RomanianIndexUnavailable(Exception):
    pass


class StanzaIndexUnavailable(Exception):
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

    def __call__(self, question, strategy, method, *, rrf_values=None, rrf_k=DEFAULT_RRF_K,
                 expansion_result=None):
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
            retrieval_question = question
            keyword_search = store.search_keywords
            if method in ("bm25_romanian", "hybrid_romanian"):
                keyword_search = store.search_romanian_keywords
            elif method in EXPANDED_METHODS:
                retrieval_question = (expand_question(question, lemma_mode=True)
                                      if method in STANZA_METHODS else expand_question(question))
                if expansion_result is not None:
                    expansion_result["expanded_question"] = retrieval_question
                keyword_search = store.search_stanza_keywords if method in STANZA_METHODS else store.search_romanian_keywords
            if rrf_values is not None:
                candidates = hybrid_candidates(retrieval_question, self, store, keyword_search)
                return {
                    k: [asdict(hit) for hit in fuse_rrf(*candidates, limit=PRIMARY_LIMIT, rrf_k=k)]
                    for k in rrf_values
                }
            if method in LEXICAL_METHODS:
                chunks = keyword_search(retrieval_question, limit=LIMIT)
                return [{"chunk": asdict(chunk), "score": None} for chunk in chunks]
            if method == "semantic":
                hits = store.search(self.embed_query(question), limit=LIMIT)
            else:
                hits = hybrid_search(retrieval_question, self, store, keyword_search, limit=LIMIT, rrf_k=rrf_k)
            return [asdict(hit) for hit in hits]
        except MissingRomanianIndex as exc:
            raise RomanianIndexUnavailable(collection) from exc
        except MissingStanzaIndex as exc:
            raise StanzaIndexUnavailable(collection) from exc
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
                    normalize_question = stanza_lemma_text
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
            if self.path not in ("/api/search", "/api/rrf"):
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

                normalization["normalized_question"] = stanza_lemma_text(expansion_result["expanded_question"])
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
