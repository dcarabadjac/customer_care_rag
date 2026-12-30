import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

from unittest import TestCase, main
from tempfile import TemporaryDirectory
from pathlib import Path

from generation import GeneratedAnswer
from web_chat.__main__ import create_handler
from web_chat.settings import ChatSettings


def test_defaults_and_validation():
    settings = ChatSettings()
    assert (settings.pipeline, settings.reranker, settings.rerank_mode,
            settings.candidate_depth, settings.top_k) == ("decomposed", "cohere", "on", 20, 5)
    for values in ({"top_k": True}, {"reranker": "unknown"}, {"model": "arbitrary"},
                   {"candidate_depth": -1}):
        with TestCase().assertRaises(ValueError):
            ChatSettings(**values)


def test_chat_http():
    calls = []

    def answer(question, settings):
        calls.append((question, settings))
        return GeneratedAnswer("Ответ", ())

    from io import BytesIO
    from email.message import Message
    handler_class = create_handler(answer)

    def request(path, payload=None):
        handler = handler_class.__new__(handler_class)
        handler.path = path
        handler.wfile = BytesIO()
        handler.headers = Message()
        handler.send_response = lambda status: setattr(handler, "status", status)
        handler.send_header = lambda *args: None
        handler.end_headers = lambda: None
        if payload is None:
            handler.do_GET()
        else:
            body = json.dumps(payload).encode()
            handler.headers["Content-Type"] = "application/json"
            handler.headers["Content-Length"] = str(len(body))
            handler.rfile = BytesIO(body)
            handler.do_POST()
        return handler.status, json.loads(handler.wfile.getvalue())

    status, body = request("/api/settings")
    assert status == 200 and body["defaults"] == asdict(ChatSettings())
    status, body = request("/api/chat", {"question": " Вопрос ", "settings": {"top_k": 10}})
    assert status == 200 and body["text"] == "Ответ"
    assert calls[0][0] == "Вопрос" and calls[0][1].top_k == 10
    for payload in ({"question": ""}, {"question": "x", "settings": {"top_k": 999}},
                    {"question": "x", "settings": {"unknown": 1}}):
        assert request("/api/chat", payload)[0] == 400
    assert len(calls) == 1


def test_decomposed_pipeline(tmp_path):
    from web_chat.decomposed import ChatPipeline
    args = SimpleNamespace(qdrant_url="http://localhost", collection="test",
                           embedding_model="eu.cohere.embed-v4:0", aws_region=None)
    pipeline = ChatPipeline(args, tmp_path)
    part = {"question": "q", "route": "general"}
    hit = {"chunk": {"id": "1", "embedding_text": "Evidence",
                     "metadata": {"source": "doc", "pages": [2]}}}
    with patch("web_chat.decomposed.plan_batch", return_value={
            __import__("hashlib").sha256(b"q").hexdigest(): {"subqueries": [part]}}), \
         patch("web_chat.decomposed.rank_parts", return_value=[[hit]]) as rank, \
         patch("retriever_eval.generation_eval.generate", return_value="Ответ [1]"):
        result = pipeline("q", ChatSettings())
    assert result.text == "Ответ [1]" and result.sources[0].pages == (2,)
    assert rank.call_args.kwargs["rerank_mode"] == "on"


class WebChatTests(TestCase):
    def test_settings(self):
        test_defaults_and_validation()

    def test_http(self):
        test_chat_http()

    def test_pipeline(self):
        with TemporaryDirectory() as directory:
            test_decomposed_pipeline(Path(directory))


if __name__ == "__main__":
    main()
