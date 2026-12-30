"""Build a read-only comparison of saved RAG runs. No model calls."""
import csv
import json
import os
import sqlite3
import statistics
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from retriever_eval.generation_eval import (
    CLAUDE_ANSWER_PROMPT_VERSION, CLAUDE_STRICT_PROMPT_VERSION,
    LUNA_STRICT_PROMPT_VERSION, EMBEDDING,
)
from retriever_eval.generation_judge import is_claude
from retriever_eval.judge import judge_model

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "multi_ro": ("multi_evidence_pilot_ro.sqlite3", "eval/multi_evidence/pilot_ro.jsonl"),
    "multi": ("multi_evidence_pilot.sqlite3", "eval/multi_evidence/pilot.jsonl"),
    "base": ("questions.sqlite3", None),
}
GEN = ("faithfulness", "relevancy", "factual_precision", "factual_recall", "factual_correctness")
RET = ("context_precision", "context_recall")


def digest(value, **kwargs):
    return sha256(json.dumps(value, **kwargs).encode()).hexdigest()


def config_label(config):
    return json.dumps({k: v for k, v in config.items() if k != "top_k"},
                      ensure_ascii=False, sort_keys=True)


def references(dataset, source):
    if source:
        with (ROOT / source).open(encoding="utf-8") as stream:
            return {c["id"]: (c["question"], c.get("reference"))
                    for c in map(json.loads, stream)}
    path = ROOT / "data/retriever_quality.sqlite3"
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        return {key: (json.loads(payload)["user_input"], ref)
                for key, payload, ref in db.execute(
                    "SELECT s.id,s.payload,l.reference FROM snapshots s JOIN quality_labels l ON s.id=l.id")}


def gold_cases(path):
    from retriever_eval.database import _restore_chunk_text, _add_semantic
    cases = {}
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        for q, question, metadata in db.execute("SELECT * FROM questions ORDER BY rowid"):
            case = json.loads(metadata)
            case["expected_chunks"] = {s: [] for s in case.get("expected_chunks", {})}
            cases[q] = dict(case, question=question)
        for q, strategy, cid, evidence, metadata in db.execute(
                "SELECT * FROM expected_chunks ORDER BY rowid"):
            chunk = dict(json.loads(metadata), id=cid, evidence_ids=json.loads(evidence))
            cases[q]["expected_chunks"].setdefault(strategy, []).append(_restore_chunk_text(strategy, chunk))
    for strategy in ("semantic", "semantic_080"):
        _add_semantic(cases, strategy)
    return cases


def gold_strategy(fp, result, question, case):
    model, judge = result["model"], result["judge"]
    ids = [p["id"] for p in result.get("passages", [])]
    region = os.getenv("BEDROCK_REGION") or "eu-north-1"
    aws = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "eu-north-1"
    if ".openai." in model:
        aws = region
    matches = []
    for strategy, chunks in case["expected_chunks"].items():
        if not chunks or ids != [c["id"] for c in chunks]:
            continue
        signature = [1, "gold", question, model, judge, EMBEDDING, 1536, "search_query",
                     "ragas-0.4.4", chunks, "all-reference-chunks-v1", aws, region]
        if strategy != "paragraph":
            signature.insert(11, strategy)
        if is_claude(model):
            signature.append(CLAUDE_ANSWER_PROMPT_VERSION)
            if result.get("prompt_variant") == "strict":
                signature.append(CLAUDE_STRICT_PROMPT_VERSION)
        elif model.endswith("gpt-6-luna") and result.get("prompt_variant") == "strict":
            signature.append(LUNA_STRICT_PROMPT_VERSION)
        if digest(signature, sort_keys=True) == fp:
            matches.append(strategy)
    return matches[0] if len(matches) == 1 else None


def matches_generation(fp, result, question, config, snapshot_fp, k):
    passages = result.get("passages", [])
    model, judge = result.get("model"), result.get("judge")
    if not model or not judge:
        return False
    signature = [1, "v2", question, model, judge, EMBEDDING, 1536, "search_query",
                 "ragas-0.4.4", [config["strategy"], config["reranker"], snapshot_fp,
                               passages, f"top{k}-unlimited-v2"]]
    region = os.getenv("BEDROCK_REGION") or "eu-north-1"
    aws = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "eu-north-1"
    if ".openai." in model:
        aws = region
    signature.extend([aws, region])
    strict = result.get("prompt_variant") == "strict"
    if is_claude(model):
        signature.append(CLAUDE_ANSWER_PROMPT_VERSION)
        if strict:
            signature.append(CLAUDE_STRICT_PROMPT_VERSION)
    elif model.endswith("gpt-6-luna") and strict:
        signature.append(LUNA_STRICT_PROMPT_VERSION)
    return digest(signature, sort_keys=True) == fp


def build():
    groups = defaultdict(dict)
    region = os.getenv("BEDROCK_REGION") or "eu-north-1"
    for dataset, (filename, source) in DATASETS.items():
        path = ROOT / "data" / filename
        if not path.exists():
            continue
        refs = references(dataset, source)
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
            scores = defaultdict(dict)
            if "ragas_retrieval_scores" in tables:
                for fp, metric, value in db.execute("SELECT * FROM ragas_retrieval_scores"):
                    scores[fp][metric] = value
            traces = defaultdict(list)
            if "ragas_retrieval_traces" in tables:
                for q, fp, raw in db.execute(
                        "SELECT question_id,fingerprint,payload FROM ragas_retrieval_traces ORDER BY id"):
                    trace = json.loads(raw)
                    config = trace.get("config", {})
                    if "final" not in trace:
                        continue
                    if "pipeline" not in config:
                        if not trace.get("reference"):
                            continue
                        for k in (5, 10):
                            sample = dict(user_input=trace["question"], reference=trace["reference"],
                                          retrieved_contexts=[h["chunk"]["embedding_text"] for h in trace["final"][:k]])
                            cache = [sample, judge_model(), "ragas-0.4.4", region]
                            if config.get("reranker") == "cohere":
                                cache.append("cohere.rerank-v3-5:0:eu-central-1:v1")
                            cache.append(trace.get("preprocessing", "experimental"))
                            values = scores.get(digest(cache, sort_keys=True), {})
                            if values:
                                key = (dataset, "Retriever", k, config_label(config), "", "")
                                groups[key][q] = {m: values.get(m) for m in RET}
                        continue
                    traces[q].append((fp, config, trace["final"]))
                    if q not in refs or not refs[q][1]:
                        continue
                    question, reference = refs[q]
                    for k in (5, 10):
                        hits = trace["final"][:k]
                        sample = dict(user_input=question, reference=reference,
                                      retrieved_contexts=[h["chunk"]["embedding_text"] for h in hits])
                        sig = digest(["shared-v1", fp, k, sample, judge_model(), "ragas-0.4.4"],
                                     sort_keys=True)
                        values = scores.get(sig, {})
                        if not values:
                            legacy = digest([sample, judge_model(), "ragas-0.4.4", region], sort_keys=True)
                            values = scores.get(legacy, {})
                        if values:
                            key = (dataset, "Retriever", k, config_label(config), "", "")
                            groups[key][q] = {m: values.get(m) for m in RET}
            if "generation_eval" not in tables:
                continue
            gold = gold_cases(path)
            for q, fp, raw in db.execute("SELECT question_id,fingerprint,result FROM generation_eval ORDER BY rowid"):
                result = json.loads(raw)
                if q not in refs or not result.get("answer") or not result.get("scores"):
                    continue
                question = refs[q][0]
                cfg_text, k, section = "", None, None
                if result.get("route") is None:
                    strategy = gold_strategy(fp, result, question, gold[q]) if q in gold else None
                    if not strategy or strategy == "paragraph":
                        continue
                    section = "Generation · gold"
                    cfg_text = config_label({"gold_strategy": strategy})
                else:
                    ids = [p["id"] for p in result.get("passages", [])]
                    for snapshot_fp, config, hits in reversed(traces[q]):
                        for top_k in (5, 10):
                            if ids != [h["chunk"]["id"] for h in hits[:top_k]]:
                                continue
                            if matches_generation(fp, result, question, config, snapshot_fp, top_k):
                                cfg_text = config_label(config)
                                k, section = top_k, "Retrieval + Generation"
                                break
                        if section:
                            break
                if not section:
                    continue  # Older runs cannot be reliably linked to a configuration.
                key = (dataset, section, k, cfg_text, result.get("model", ""),
                       json.dumps([result.get("judge"), result.get("prompt_variant", "standard"),
                                   result.get("factual_judge_version"),
                                   result.get("relevancy_judge_version")]))
                groups[key][q] = {m: result["scores"].get(m) for m in GEN}
    rows = []
    for key, questions in sorted(groups.items(), key=lambda x: str(x[0])):
        dataset, section, k, config, model, judge = key
        row = dict(dataset=dataset, section=section, top_k=k, config=config, model=model, judge=judge,
                   questions=len(questions))
        retrieval = groups.get((dataset, "Retriever", k, config, "", ""), {}) if section == "Retrieval + Generation" else {}
        for metric in (*RET, *GEN):
            source = retrieval if metric in RET and section == "Retrieval + Generation" else questions
            vals = [source[q][metric] for q in questions
                    if q in source and isinstance(source[q].get(metric), (float, int))]
            row[metric] = round(statistics.mean(vals), 4) if vals else None
            row[metric + "_n"] = len(vals)
        rows.append(row)
    return rows


def markdown(rows):
    lines = ["# Сравнение RAG", "",
             "Средние по сохранённым оценкам. n показывает число вопросов с оценкой. "
             "Для совместного прогона метрики Retriever берутся по вопросам этого прогона. "
             "Прочерк означает отсутствие сопоставимой оценки.", ""]
    labels = {}
    for row in rows:
        if row["config"] and row["config"] not in labels:
            labels[row["config"]] = f"R{len(labels) + 1}"
    lines += ["| Набор | Этап | Top-K | Настройки | Модель | n | C.Prec | C.Rec | Faith | Rel | F.Prec | F.Rec | F1 |",
              "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def metric(row, key):
        return f"{row[key]:.3f} ({row[key + '_n']})" if row[key] is not None else "—"
    for row in rows:
        cells = [row["dataset"], row["section"], str(row["top_k"] or "—"),
                 labels.get(row["config"], "gold"), row["model"] or "—", str(row["questions"])]
        cells += [metric(row, key) for key in (*RET, *GEN)]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Настройки", ""]
    lines += [f"- **{label}** `{config}`" for config, label in labels.items()]
    lines += ["", "Полные сведения о судье и версии оценки находятся в comparison.csv.",
              "Старые прогоны без однозначной связи с конфигурацией исключены."]
    return "\n".join(lines) + "\n"


def local_retrieval():
    """Exact evidence coverage from saved rankings, independent of RAGAS."""
    from retriever_eval.__main__ import grade
    grouped = defaultdict(dict)
    for dataset, (filename, source) in DATASETS.items():
        if not source:
            continue
        with (ROOT / source).open(encoding="utf-8") as stream:
            cases = {c["id"]: c for c in map(json.loads, stream)}
        path = ROOT / "data" / filename
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            for q, raw in db.execute("SELECT question_id,payload FROM ragas_retrieval_traces ORDER BY id"):
                trace = json.loads(raw)
                config = trace.get("config", {})
                strategy = config.get("strategy")
                if not strategy and config.get("collection") == "chunks_bedrock_cohere_v4":
                    strategy = "paragraph"
                if q not in cases or not strategy or "final" not in trace or not cases[q]["expected_chunks"].get(strategy):
                    continue
                for k in (5, 10):
                    result = grade(cases[q], strategy, [dict(h) for h in trace["final"][:k]])
                    grouped[(dataset, config_label(config), k)][q] = (
                        result["hit"] if k == 5 else result["hit_at_10"],
                        result["complete"] if k == 5 else result["complete_at_10"])
    return grouped


def local_markdown(grouped):
    lines = ["", "## Retrieval по размеченным фрагментам", "",
             "Локальная проверка покрытия эталонных фрагментов по ID и тексту. "
             "Hit требует хотя бы один фрагмент, Complete требует все. Это отдельные метрики.", "",
             "| Набор | Top-K | Настройки | n | Hit | Complete |", "|---|---:|---|---:|---:|---:|"]
    for (dataset, config, k), values in sorted(grouped.items()):
        hits, complete = zip(*values.values())
        lines.append(f"| {dataset} | {k} | `{config}` | {len(values)} | "
                     f"{statistics.mean(hits):.3f} | {statistics.mean(complete):.3f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    rows = build()
    out = ROOT / "artifacts/rag_comparison"
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (out / "comparison.md").write_text(markdown(rows) + local_markdown(local_retrieval()), encoding="utf-8")
    print(f"{len(rows)} rows → {out}")
