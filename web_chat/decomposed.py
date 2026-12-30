"""Run the configured retrieval and generation pipeline for the chat."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import re

from generation import GeneratedAnswer
from retrieval.context import build_context
from retrieval.reranker import CohereReranker, LocalReranker
from retriever_eval.__main__ import Search
from retriever_eval.database import QuestionDB
from retriever_eval.decomposition import plan_batch, rank_parts, rrf_merge
from retriever_eval.router import route_batch

from .settings import ChatSettings


class ChatPipeline:
    def __init__(self, args, directory):
        self.database = QuestionDB(Path(directory) / "chat.sqlite3")
        self.search = Search(args.qdrant_url, {"semantic_080": args.collection},
                             args.embedding_model, args.aws_region, database=self.database)
        self.rerankers = {"cohere": CohereReranker(), "bge": LocalReranker(self.database)}

    def __call__(self, question, settings: ChatSettings):
        key = sha256(question.encode()).hexdigest()
        with self.database.connect() as db:
            db.execute("INSERT OR IGNORE INTO questions VALUES (?, ?, '{}')", (key, question))
        reranker = self.rerankers[settings.reranker]
        if settings.pipeline == "decomposed":
            plan = plan_batch(self.database, {key: question}, normalize=True,
                              cache_only=False, romanian=True)[key]
            parts = plan["subqueries"]
        else:
            route = (route_batch(self.database, {key: question})["routes"][key]
                     if settings.rerank_mode == "llm" else "general")
            parts = [{"question": question, "route": route}]
        if settings.pipeline == "decomposed":
            rankings = rank_parts(parts, self.search, key, reranker, settings.per_subquestion,
                                  bm25_preprocessing="experimental", strategy="semantic_080",
                                  rerank_mode=settings.rerank_mode,
                                  candidate_limit=settings.candidate_depth)
            hits = rrf_merge(rankings, limit=settings.top_k, rrf_k=1)
        else:
            part = parts[0]
            use_rank = settings.rerank_mode == "on" or (
                settings.rerank_mode == "llm" and part["route"] == "general")
            hits = self.search(question, "semantic_080", "hybrid_stanza_llm",
                               question_id=key, limit=settings.candidate_depth if use_rank else settings.top_k,
                               rrf_k=1, bm25_preprocessing="experimental")
            if use_rank:
                hits = reranker.rank(question, hits, settings.top_k)
            hits = hits[:settings.top_k]
        context = build_context([SimpleNamespace(chunk=SimpleNamespace(**h["chunk"])) for h in hits],
                                max_chars=8000)
        if not context.text:
            return GeneratedAnswer("Answer not available", ())
        from retriever_eval.generation_eval import generate, CLAUDE_STRICT_INSTRUCTIONS
        text = generate(question, context, settings.model,
                        system_instructions=CLAUDE_STRICT_INSTRUCTIONS
                        if settings.prompt == "strict" else None)
        labels = set(re.findall(r"\[[0-9]+\]", text))
        return GeneratedAnswer(text, tuple(s for s in context.sources if s.label in labels),
                               tuple(sorted(labels - {s.label for s in context.sources})))
