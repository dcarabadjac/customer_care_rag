"""Build retrieval-only evaluation inputs without calling a generator or judge."""
import json
import re
import sqlite3
from pathlib import Path
from statistics import mean

from .prepare_quality import K, OUTPUT, metrics

ROOT = Path("eval/quality")


def reference(row, overrides):
    key = row["id"].removeprefix("ret-")
    if key in overrides:
        return overrides[key], "authored"
    evidence = row["evidence"][0]
    if row["kind"] != "tariff":
        if row["language"] != "ro" or len(row["evidence"]) != 1:
            raise ValueError(key)
        return re.sub(r"^[•\s]*(?:\d+(?:\.\d+)*\.?\s+)?", "", evidence).rstrip(";").strip(), "extract"
    value = re.search(r"^(?:Valoare|Comision): (.+)$", evidence, re.M)[1].strip()
    value = re.sub(r" +\(\d+\)$", "", value)
    question = row["user_input"].rstrip("?")
    if row["language"] == "ru":
        subject = re.split("для пакета ", question, maxsplit=1)[1]
        value = re.sub("gratuit", "бесплатно", value, flags=re.I)
        value = value.replace("1 - pentru fiecare copil al titularului de cont (7-18 ani)",
                              "по одной карте на каждого ребёнка владельца счёта от 7 до 18 лет")
        return f"Для пакета {subject} в тарифах указано — {value}.", "tariff"
    subject = re.sub(r"^Care este ", "", question)
    value = value.replace("лет", "ani")
    return f"{subject[0].upper()}{subject[1:]} — {value}.", "tariff"


def sample(row, answer, k):
    return dict(user_input=row["user_input"], reference=answer,
                reference_contexts=row["reference_contexts"], reference_context_ids=row["reference_context_ids"],
                retrieved_contexts=row["retrieved_contexts"][:k], retrieved_context_ids=row["retrieved_context_ids"][:k])


def export():
    overrides = dict(line.split(" ", 1) for line in (ROOT/"answers.txt").read_text().splitlines())
    with sqlite3.connect(OUTPUT) as db:
        rows = [json.loads(raw) for raw, in db.execute("SELECT payload FROM snapshots ORDER BY id")]
        if len(rows) != 400:
            raise ValueError("Expected all 400 questions")
        db.execute("""CREATE TABLE IF NOT EXISTS quality_labels (
            id TEXT PRIMARY KEY, reference TEXT, origin TEXT, status TEXT, metrics TEXT)""")
        responses = []
        for row in rows:
            answer, origin = reference(row, overrides)
            scores = {k: metrics(row, k) for k in K}
            responses.append((row["id"], answer, origin, "draft", json.dumps(scores)))
        db.executemany("""INSERT INTO quality_labels VALUES (?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET metrics=excluded.metrics,
            reference=CASE WHEN status='draft' THEN excluded.reference ELSE reference END,
            origin=CASE WHEN status='draft' THEN excluded.origin ELSE origin END""", responses)
        labels = {key: (answer, origin, status) for key, answer, origin, status in
                  db.execute("SELECT id,reference,origin,status FROM quality_labels")}
    with (ROOT/"references.jsonl").open("w", encoding="utf8") as refs, \
         (ROOT/"ragas_top20.jsonl").open("w", encoding="utf8") as samples, \
         (ROOT/"rankings.jsonl").open("w", encoding="utf8") as ranks:
        for row in rows:
            answer, origin, status = labels[row["id"]]
            fields = ("id","user_input","language","kind","source","pages","reference_context_ids","evidence","evidence_ids")
            info = {k: row[k] for k in fields}
            info.update(reference=answer, origin=origin, status=status)
            for file, obj in [(refs,info),(samples,sample(row,answer,20)),(ranks,row)]:
                print(json.dumps(obj, ensure_ascii=False, allow_nan=False),file=file)
    report = {}
    for k in K:
        values = [metrics(row,k) for row in rows]
        report[k] = {name: mean(v[name] for v in values) for name in values[0]}
    (ROOT/"metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    export()
