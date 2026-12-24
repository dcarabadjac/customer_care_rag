"""Persist successful per-question grades and keep recent comparisons in RAM."""
from collections import OrderedDict
from hashlib import sha256
import json
import os
from threading import Lock

from retrieval.reranker import VERSION as RERANK_VERSION
from .query_expansion import LEMMA_PROMPT


class StatisticsCache:
    def __init__(self, database, cases):
        self.database = database
        self.lock = Lock()
        self.memory = OrderedDict()
        self.dataset = sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
        # Reuse scores only for the exact unchanged subset before compound cases were added.
        original = {k: v for k, v in cases.items() if not v.get("components")}
        self.previous = (sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
                         if original and len(original) < len(cases) else None)
        with database.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS search_statistics (
                settings TEXT NOT NULL, question_id TEXT NOT NULL,
                metrics TEXT NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(settings, question_id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS search_statistics_traces (
                settings TEXT NOT NULL, question_id TEXT NOT NULL,
                payload TEXT NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(settings, question_id))""")

    def key(self, url, collection, strategy, method, model, dimensions, rank, depth=0, reranker_version=RERANK_VERSION):
        settings = dict(version=1, dataset=self.dataset, endpoint=sha256(url.encode()).hexdigest(),
                        collection=collection, strategy=strategy, method=method,
                        model=model, dimensions=dimensions, rrf_k=rank)
        if depth:
            settings.update(reranker=reranker_version, rerank_candidates=depth)
        if method == "hybrid_stanza_llm":
            settings["semantic_input"] = "original"
        if method.endswith("_stanza_llm"):
            from vector_store.stanza_romanian import stanza_cache_version
            settings.update(prompt=sha256(LEMMA_PROMPT.encode()).hexdigest(),
                            llm=os.getenv("OPENAI_CHAT_MODEL") or "gpt-4.1-mini",
                            stanza=stanza_cache_version())
        return json.dumps(settings, sort_keys=True)

    def read(self, key, *, require_trace=False):
        with self.lock:
            if require_trace:
                with self.database.connect() as db:
                    rows = db.execute("""SELECT s.question_id, s.metrics FROM search_statistics s
                        JOIN search_statistics_traces t ON t.settings=s.settings AND t.question_id=s.question_id
                        WHERE s.settings=?""", (key,))
                    return {qid: json.loads(metrics) for qid, metrics in rows}, "sqlite"
            if key in self.memory:
                self.memory.move_to_end(key)
                return self.memory[key].copy(), "memory"
            with self.database.connect() as db:
                rows = db.execute("SELECT question_id, metrics FROM search_statistics WHERE settings=?", (key,))
                values = {qid: json.loads(metrics) for qid, metrics in rows}
                if self.previous:
                    previous = json.dumps(dict(json.loads(key), dataset=self.previous), sort_keys=True)
                    for qid, metrics in db.execute(
                            "SELECT question_id, metrics FROM search_statistics WHERE settings=?", (previous,)):
                        if qid not in values:
                            values[qid] = json.loads(metrics)
            self.memory[key] = values
            if len(self.memory) > 128:
                self.memory.popitem(last=False)
            return values.copy(), "sqlite"

    def save(self, key, qid, metrics, trace=None):
        with self.lock:
            with self.database.connect() as db:
                db.execute("""INSERT OR REPLACE INTO search_statistics(settings, question_id, metrics)
                              VALUES (?, ?, ?)""", (key, qid, json.dumps(metrics)))
                if trace is not None:
                    db.execute("""INSERT OR REPLACE INTO search_statistics_traces(settings, question_id, payload)
                                  VALUES (?, ?, ?)""", (key, qid, json.dumps(trace, ensure_ascii=False)))
                else:
                    db.execute("DELETE FROM search_statistics_traces WHERE settings=? AND question_id=?", (key, qid))
            if key in self.memory:
                self.memory[key][qid] = metrics
