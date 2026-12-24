"""Run the Customer Care RAG web chat on loopback."""

import argparse
import errno
import json
import logging
import os
from contextlib import ExitStack
from tempfile import TemporaryDirectory
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/chat.css": ("chat.css", "text/css; charset=utf-8"),
    "/chat.js": ("chat.js", "text/javascript; charset=utf-8"),
}
MAX_BODY = 32_768
MAX_QUESTION = 2_000


def create_handler(answer):
    class ChatHandler(BaseHTTPRequestHandler):
        def respond(self, status, content_type, data):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def respond_json(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.respond(status, "application/json; charset=utf-8", data)

        def do_GET(self):
            asset = ASSETS.get(self.path)
            if asset is None:
                self.respond_json(404, {"error": "Страница не найдена."})
                return
            name, content_type = asset
            self.respond(200, content_type, (STATIC / name).read_bytes())

        def do_POST(self):
            if self.path != "/api/chat":
                self.respond_json(404, {"error": "Маршрут не найден."})
                return
            if self.headers.get_content_type() != "application/json":
                self.respond_json(415, {"error": "Ожидается запрос в формате JSON."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    raise ValueError("Invalid content length")
                payload = json.loads(self.rfile.read(length))
                question = payload.get("question") if isinstance(payload, dict) else None
                if not isinstance(question, str) or not 0 < len(question.strip()) <= MAX_QUESTION:
                    raise ValueError("Invalid question")
                question = question.strip()
            except ValueError:
                self.respond_json(400, {"error": "Введите вопрос длиной до 2000 символов."})
                return

            try:
                result = asdict(answer(question))
            except Exception as exc:
                logging.error("Chat request failed (%s)", type(exc).__name__)
                self.respond_json(502, {"error": "Не удалось получить ответ. Проверьте подключение к Qdrant, коллекцию и настройки OpenAI."})
                return
            self.respond_json(200, result)

    return ChatHandler


def main():
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI

    from embedding.providers import DEFAULT_MODEL, MODELS, create_embeddings
    from pipeline import answer_from_qdrant

    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    parser.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION"))
    parser.add_argument("--embedding-model", choices=MODELS, default=DEFAULT_MODEL)
    parser.add_argument("--aws-region", help="AWS region for Amazon Bedrock")
    parser.add_argument("--chat-model", default=os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"))
    parser.add_argument("--decompose", action="store_true",
                        help="Use the default decomposed hybrid search pipeline")
    parser.add_argument("--legacy-search", action="store_true",
                        help="Use the original single-query search pipeline")
    parser.add_argument("--reranker", choices=("bge", "cohere"), default="bge",
                        help="Reranker for general subquestions (cohere uses paid Bedrock requests)")
    args = parser.parse_args()
    if args.decompose and args.legacy_search:
        parser.error("--decompose and --legacy-search cannot be used together")
    if not args.collection:
        parser.error("set QDRANT_COLLECTION or pass --collection")
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("set OPENAI_API_KEY in the environment or in .env")

    embeddings = None if not args.legacy_search else create_embeddings(
        args.embedding_model, aws_region=args.aws_region,
        openai_options={"request_timeout": 30, "max_retries": 0},
    )
    chat_model = ChatOpenAI(model=args.chat_model, timeout=30, max_retries=0)

    def answer(question):
        return answer_from_qdrant(
            question,
            qdrant_url=args.qdrant_url,
            collection_name=args.collection,
            embedding_model=embeddings,
            chat_model=chat_model,
        )

    with ExitStack() as stack:
        if not args.legacy_search:
            from .decomposed import make_answer
            directory = stack.enter_context(TemporaryDirectory())
            answer = make_answer(args, chat_model, directory)
        try:
            server = ThreadingHTTPServer(("127.0.0.1", args.port), create_handler(answer))
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            parser.exit(1, f"Порт {args.port} уже занят. Укажите другой через --port или остановите запущенный сервер.\n")

        stack.enter_context(server)
        print(f"Customer Care RAG: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
