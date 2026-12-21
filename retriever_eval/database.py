"""SQLite storage for the evaluation set and model outputs."""
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import struct
from functools import lru_cache

DEFAULT_DB = Path("data/questions.sqlite3")
DEFAULT_SOURCE = Path("eval/retriever_questions.jsonl")


@lru_cache(maxsize=4)
def _chunk_texts(strategy):
    suffixes = {"paragraph": "", "section": "-section",
                "section_with_parent": "-section_with_parent", "sliding_window": "-sliding_window"}
    if strategy not in suffixes:
        raise ValueError(f"Неизвестная стратегия чанкинга: {strategy}")
    path = Path("parsed") / f"chunks{suffixes[strategy]}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл чанков: {path}")
    with path.open(encoding="utf-8") as stream:
        return {c["id"]: c["embedding_text"] for c in map(json.loads, stream) if c}


def _restore_chunk_text(strategy, chunk):
    if "text" not in chunk:
        texts = _chunk_texts(strategy)
        if chunk["id"] not in texts:
            raise ValueError(f"Чанк {chunk['id']} не найден для стратегии {strategy}")
        chunk["text"] = texts[chunk["id"]]
    return chunk


class QuestionDB:
    def __init__(self, path=DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS questions (
                    id TEXT PRIMARY KEY, question TEXT NOT NULL, metadata TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS expected_chunks (
                    question_id TEXT REFERENCES questions ON DELETE CASCADE,
                    strategy TEXT, chunk_id TEXT, evidence_ids TEXT, metadata TEXT,
                    PRIMARY KEY(question_id, strategy, chunk_id)
                );
                CREATE TABLE IF NOT EXISTS question_processing (
                    question_id TEXT REFERENCES questions ON DELETE CASCADE,
                    stage TEXT, input_text TEXT, version TEXT, output_text TEXT NOT NULL,
                    PRIMARY KEY(question_id, stage, input_text, version)
                );
                CREATE TABLE IF NOT EXISTS question_embeddings (
                    question_id TEXT REFERENCES questions ON DELETE CASCADE,
                    input_text TEXT, model TEXT, dimensions INTEGER, vector BLOB NOT NULL,
                    PRIMARY KEY(question_id, input_text, model, dimensions),
                    CHECK(length(vector) = 4 * dimensions)
                );
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def load(self, source=None):
        with self.connect() as db:
            if source is not None or not db.execute("SELECT 1 FROM questions LIMIT 1").fetchone():
                self._import(db, source or DEFAULT_SOURCE)
            cases = {}
            for key, text, metadata in db.execute("SELECT * FROM questions ORDER BY rowid"):
                case = json.loads(metadata)
                cases[key] = dict(case, id=key, question=text)
            for key, strategy, chunk, evidence, metadata in db.execute(
                    "SELECT * FROM expected_chunks ORDER BY rowid"):
                reference = dict(json.loads(metadata), id=chunk, evidence_ids=json.loads(evidence))
                cases[key]["expected_chunks"][strategy].append(_restore_chunk_text(strategy, reference))
            return cases

    @staticmethod
    def _import(db, source):
        seen = set()
        db.execute("DELETE FROM expected_chunks")
        with Path(source).open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                case = json.loads(line)
                key, question = case.pop("id"), case.pop("question")
                if key in seen or not question.strip() or not case["expected_chunks"]:
                    raise ValueError(f"Invalid or duplicate case {key}")
                seen.add(key)
                for field in ("expected_document", "expected_pages", "kind", "evidence"):
                    if not case.get(field):
                        raise ValueError(f"Missing {field} for {key}")
                chunks = case.pop("expected_chunks")
                case["expected_chunks"] = dict.fromkeys(chunks, [])
                db.execute("DELETE FROM questions WHERE id=? AND question<>?", (key, question))
                db.execute("""INSERT INTO questions VALUES (?,?,?)
                              ON CONFLICT(id) DO UPDATE SET metadata=excluded.metadata""",
                           (key, question, json.dumps(case, ensure_ascii=False)))
                for strategy, items in chunks.items():
                    for item in items:
                        db.execute("INSERT INTO expected_chunks VALUES (?,?,?,?,?)",
                                   (key, strategy, item.pop("id"), json.dumps(item.pop("evidence_ids")),
                                    json.dumps(item, ensure_ascii=False)))
        if not seen:
            raise ValueError("Empty dataset")
        stale = set(row[0] for row in db.execute("SELECT id FROM questions")) - seen
        db.executemany("DELETE FROM questions WHERE id=?", [(key,) for key in stale])

    def process(self, key, stage, text, version, compute):
        params = (key, stage, text, version)
        with self.connect() as db:
            row = db.execute("""SELECT output_text FROM question_processing
                                WHERE question_id=? AND stage=? AND input_text=? AND version=?""",
                             params).fetchone()
            if row:
                return row[0]
            result = compute(text)
            db.execute("INSERT INTO question_processing VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
                       (*params, result))
            return result

    def vector(self, key, text, model, size):
        with self.connect() as db:
            row = db.execute("""SELECT vector FROM question_embeddings
                                WHERE question_id=? AND input_text=? AND model=? AND dimensions=?""",
                             (key, text, model, size)).fetchone()
            return list(struct.unpack(f"<{size}f", row[0])) if row else None

    def save_vectors(self, entries, vectors, model, size):
        with self.connect() as db:
            db.executemany("INSERT OR REPLACE INTO question_embeddings VALUES (?,?,?,?,?)",
                           [(key, text, model, size, struct.pack(f"<{size}f", *vector))
                            for (key, text), vector in zip(entries, vectors, strict=True)])
