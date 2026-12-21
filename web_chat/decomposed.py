"""Optional multi-intent chat with an ephemeral cache."""
from hashlib import sha256
from pathlib import Path

from generation import generate_answer
from retrieval.context import grouped_context
from retrieval.reranker import LocalReranker
from retriever_eval.__main__ import Search
from retriever_eval.database import QuestionDB
from retriever_eval.decomposition import plan_batch, rank_parts


def make_answer(args, chat_model, directory):
    database = QuestionDB(Path(directory) / "chat.sqlite3")
    search = Search(args.qdrant_url, {"paragraph": args.collection}, args.embedding_model,
                    args.aws_region, database=database)
    reranker = LocalReranker(database)

    def answer(question):
        key = sha256(question.encode()).hexdigest()
        with database.connect() as db:
            db.execute("INSERT OR IGNORE INTO questions VALUES (?, ?, '{}')", (key, question))
        plan = plan_batch(database, {key: question}, normalize=False, cache_only=False)[key]
        parts = plan["subqueries"]
        rankings = rank_parts(parts, search, key, reranker, 5)
        return generate_answer(question, grouped_context(parts, rankings), chat_model)

    return answer
