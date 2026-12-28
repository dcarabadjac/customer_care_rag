"""Compare saved, aligned generation runs without model calls."""
import json
import sqlite3
import statistics
from pathlib import Path
from .relevancy_judge import VERSION as RELEVANCY_VERSION

SERIES = (
    ("GPT-6.3 Astra · Top-5", "global.openai.gpt-6.3-astra", 5),
    ("GPT-6.3 Astra · Top-10", "global.openai.gpt-6.3-astra", 10),
    ("Claude Opus 4.6 · Top-10", "eu.anthropic.claude-opus-4-6-v1", 10),
    ("Claude Opus 5.6 · Top-10", "global.anthropic.claude-opus-5-6", 10),
)
METRICS = ("faithfulness", "relevancy", "factual_precision", "factual_recall", "factual_correctness")
JUDGE = "global.openai.gpt-6-luna"
VERSION = "direct-factual-v2"


def compare_models(database):
    path = Path(database).resolve()
    versions = {version: [{} for _ in SERIES] for version in
                ("ragas", "direct-relevancy-v1", RELEVANCY_VERSION)}
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='generation_eval'").fetchone():
            return {"series": [], "count": 0}
        for question_id, raw in db.execute("SELECT question_id,result FROM generation_eval ORDER BY rowid"):
            result = json.loads(raw)
            # The fixed comparison series uses the standard generation prompt.
            if result.get("prompt_variant", "standard") != "standard":
                continue
            scores = result.get("scores", {})
            version = result.get("relevancy_judge_version", "ragas")
            if version not in versions:
                continue
            groups = versions[version]
            if (result.get("judge") != JUDGE or result.get("factual_judge_version") != VERSION
                    or not all(isinstance(scores.get(k), (int, float)) for k in METRICS)):
                continue
            ids = [p["id"] for p in result.get("passages", [])]
            for index, (_, model, k) in enumerate(SERIES):
                if result.get("model") == model and len(ids) == k:
                    groups[index][question_id] = (scores, ids)
    version = next((v for v in (RELEVANCY_VERSION, "direct-relevancy-v1", "ragas")
                    if all(versions[v])), RELEVANCY_VERSION)
    groups = versions[version]
    common = sorted(set.intersection(*(set(group) for group in groups)))
    # Require identical Top-10 contexts and the same Top-5 prefix.
    common = [q for q in common if all(group[q][1] == groups[1][q][1]
                                       for group in groups[2:])
              and groups[0][q][1] == groups[1][q][1][:5]]
    series = []
    for (label, model, k), group in zip(SERIES, groups):
        means = {key: statistics.mean(group[q][0][key] for q in common)
                 for key in METRICS} if common else {}
        series.append(dict(label=label, model=model, k=k, scores=means))
    return {"series": series, "count": len(common), "judge": JUDGE, "factual_version": VERSION,
            "relevancy_version": version}
