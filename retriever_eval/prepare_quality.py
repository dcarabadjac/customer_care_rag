"""Offline snapshot of clean questions. Only the local Qdrant server is queried."""
import json
import math
import os
import sqlite3
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from embedding.providers import COHERE_MODEL
from retrieval.hybrid import fuse_rrf
from retrieval.reranker import LocalReranker, VERSION
from .database import QuestionDB
from .query_expansion import LEMMA_PROMPT
from .router import route_batch

K = (1, 3, 5, 10, 15, 20)
COLLECTION = "chunks_bedrock_cohere_v4"
OUTPUT = Path("data/retriever_quality.sqlite3")


def metrics(row, k):
    truth = dict(zip(row["reference_context_ids"], row["evidence_ids"], strict=True))
    ranked = row["retrieved_context_ids"][:k]
    if not truth or len(set(ranked)) != len(ranked):
        raise ValueError("Missing labels or duplicate hits")
    positions = [i for i, cid in enumerate(ranked, 1) if cid in truth]
    covered = {v for cid in ranked for v in truth.get(cid, [])}
    n = len(positions)
    dcg = sum(1 / math.log2(i + 1) for i in positions)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(truth)) + 1))
    return dict(hit=int(bool(n)), precision=n/k, recall=n/len(truth),
                f1=2*n/(k+len(truth)), complete=int(len(covered) == len(row["evidence"])),
                evidence_recall=len(covered)/len(row["evidence"]),
                mrr=1/positions[0] if n else 0,
                map=sum(i/pos for i, pos in enumerate(positions, 1))/min(k, len(truth)),
                ndcg=dcg/ideal)


def collect():
    from qdrant_client import QdrantClient
    from vector_store.qdrant import QdrantVectorStore

    db = QuestionDB()
    cases = db.load()
    routes = route_batch(db, {k: c["question"] for k, c in cases.items()}, cache_only=True)["routes"]
    reranker = LocalReranker(db)
    client = QdrantClient(url="http://127.0.0.1:6333", timeout=15)
    store = QdrantVectorStore(client, COLLECTION)
    version = (os.getenv("OPENAI_CHAT_MODEL") or "gpt-4.1-mini") + ":" + sha256(LEMMA_PROMPT.encode()).hexdigest()
    from vector_store.stanza_romanian import stanza_cache_version
    config = dict(collection=COLLECTION, model=COHERE_MODEL, dimensions=1536, strategy="paragraph",
                  method="hybrid_stanza_llm", rrf_k=1, depth=20, bge=VERSION, expansion=version,
                  stanza=stanza_cache_version())
    try:
        with db.connect() as conn, sqlite3.connect(OUTPUT) as out:
            out.execute("CREATE TABLE IF NOT EXISTS snapshots(id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            for key, case in cases.items():
                q = case["question"]
                vec = db.vector(key, q, COHERE_MODEL, 1536)
                if not vec or key not in routes:
                    raise ValueError(f"Missing vector or route: {key}")
                text = q
                processed = {}
                for stage, ver in [("llm", version), ("stanza", config["stanza"])]:
                    result = conn.execute("""SELECT output_text FROM question_processing WHERE
                        question_id=? AND input_text=? AND stage=? AND version=?""", (key, text, stage, ver)).fetchone()
                    if not result:
                        raise ValueError(f"Missing {stage}: {key}")
                    text = processed[stage] = result[0]
                semantic = store.search(vec, limit=20)
                lexical = store.search_stanza_keywords(text, limit=20, prepared=True)
                fused = fuse_rrf([h.chunk for h in semantic], lexical, limit=20, rrf_k=1)
                hits = [asdict(h) for h in fused]
                if routes[key] == "general":
                    hits = reranker.rank(q, hits, 20)
                refs = case["expected_chunks"]["paragraph"]
                row = dict(id=key, user_input=q, language=case["language"], kind=case["kind"],
                           source=case["expected_document"], pages=case["expected_pages"],
                           config=config, route=routes[key], processing=processed,
                           reference_context_ids=[c["id"] for c in refs], reference_contexts=[c["text"] for c in refs],
                           evidence=case["evidence"], evidence_ids=[c["evidence_ids"] for c in refs],
                           semantic=[(h.chunk.id, h.score) for h in semantic], bm25_ids=[c.id for c in lexical],
                           retrieved_context_ids=[h["chunk"]["id"] for h in hits],
                           retrieved_contexts=[h["chunk"]["embedding_text"] for h in hits],
                           ranking=[dict(rank=i, rrf=h["score"], bge=h.get("rerank_score"),
                                         source=h["chunk"]["metadata"]["source"], pages=h["chunk"]["metadata"]["pages"])
                                    for i,h in enumerate(hits,1)])
                if len(hits) != 20 or set().union(*row["evidence_ids"]) != set(range(1,len(row["evidence"])+1)):
                    raise ValueError(f"Incomplete snapshot: {key}")
                out.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?)", (key, json.dumps(row, ensure_ascii=False)))
            out.execute("DELETE FROM snapshots WHERE id NOT IN (" + ",".join("?" for _ in cases) + ")", list(cases))
    finally:
        client.close()


if __name__ == "__main__":
    collect()
