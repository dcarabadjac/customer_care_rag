"""Offline, serialized BGE cross-encoder inference for Retriever Eval."""
from hashlib import sha256
import gc
import math
from pathlib import Path
from threading import Lock

MODEL = "BAAI/bge-reranker-v2-m3"
REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
DIRECTORY = Path("parsed/bge-reranker-v2-m3")
MAX_LENGTH = 512
BATCH_SIZE = 4
VERSION = f"{MODEL}@{REVISION}:{MAX_LENGTH}:v1"


class RerankError(Exception):
    pass


def digest(text):
    return sha256(text.encode()).hexdigest()


class LocalReranker:
    def __init__(self, database):
        self.database = database
        self.lock = Lock()
        self.model = self.tokenizer = self.device = None
        with database.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS reranker_scores (
                version TEXT NOT NULL, question_hash TEXT NOT NULL, chunk_hash TEXT NOT NULL,
                score REAL NOT NULL, PRIMARY KEY(version, question_hash, chunk_hash))""")

    def _load(self):
        if self.model is not None:
            return
        if not (DIRECTORY / "model.safetensors").is_file():
            raise RerankError("Веса BGE не найдены. Запустите ./scripts/download_reranker.sh")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if self.device == "mps" else torch.float32
        options = dict(local_files_only=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(DIRECTORY, **options)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            DIRECTORY, use_safetensors=True, dtype=dtype, **options
        ).to(self.device).eval()

    def unload(self):
        with self.lock:
            if self.model is None:
                return
            self.model = self.tokenizer = None
            gc.collect()
            if self.device == "mps":
                import torch
                torch.mps.empty_cache()
            self.device = None

    def _score(self, question, texts):
        self._load()
        import torch
        with torch.inference_mode():
            inputs = self.tokenizer([question] * len(texts), texts, max_length=MAX_LENGTH,
                                    padding=True, truncation=True, return_tensors="pt")
            return self.model(**inputs.to(self.device)).logits.flatten().float().cpu().tolist()

    def rank(self, question, hits, limit):
        texts = [hit["chunk"]["embedding_text"] for hit in hits]
        keys = [digest(text) for text in texts]
        unique = dict(zip(keys, texts))
        qhash = digest(question)
        try:
            with self.lock:
                with self.database.connect() as db:
                    scores = dict(db.execute("""SELECT chunk_hash, score FROM reranker_scores
                        WHERE version=? AND question_hash=?""", (VERSION, qhash)))
                missing = [key for key in unique if key not in scores]
                for start in range(0, len(missing), BATCH_SIZE):
                    batch = missing[start:start + BATCH_SIZE]
                    values = self._score(question, [unique[key] for key in batch])
                    if not all(math.isfinite(v) for v in values):
                        raise RerankError("BGE вернул некорректную оценку.")
                    scores.update(zip(batch, values, strict=True))
                    with self.database.connect() as db:
                        db.executemany("INSERT OR REPLACE INTO reranker_scores VALUES (?,?,?,?)",
                                       [(VERSION, qhash, key, scores[key]) for key in batch])
        except RerankError:
            raise
        except Exception as exc:
            raise RerankError(f"Ошибка локального BGE ({type(exc).__name__}).") from exc

        ranked = sorted(range(len(hits)), key=lambda i: scores[keys[i]], reverse=True)
        return [dict(hits[i], original_rank=i + 1, rerank_score=scores[keys[i]]) for i in ranked[:limit]]


if __name__ == "__main__":
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, local_dir=DIRECTORY,
                      allow_patterns=["*.json", "model.safetensors", "sentencepiece.bpe.model"])
