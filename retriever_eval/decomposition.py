"""Independent subquery routing and balanced retrieval for the noise benchmark."""
from hashlib import sha256
import json
import os
import re
from threading import Lock

from .router import PROMPT, RouterError, structured_response

MAX_PARTS = 5
_LOCK = Lock()
_INSTRUCTIONS = PROMPT.replace("Return one label per position.", "Return one object per position.") + """
For each input return question (the whole query) and subqueries (one to five
objects containing question and route). Never transfer information between inputs.
First prepare the whole query according to the instructions below. Then separate
independently answerable intents. Split comparisons by product, channel or tariff
tier if each requires a different lookup. Keep qualifiers, lists of currencies
for one rate table, and constraints together. Do not invent missing information.
For each subquery repeat all relevant shared context: bank, service, card, package,
category, location, amount, currency, thresholds, negation and conditions.
Preserve numbers and codes exactly. Do not add answers or facts. Avoid duplicate
subqueries. For a single intent return exactly one copy of the whole query.
Classify EACH subquery independently AFTER splitting. A procedure and a fee in
one request require separate general and tariff routes, respectively.
"""
_CORRECT = """Correct typos, shorthand, transliteration and mixed scripts before splitting.
Keep Russian in Russian. Restore Romanian written in Cyrillic to Latin Romanian
with diacritics. Preserve product names and all financial terms."""
_RAW = """Copy the whole input verbatim. Do not correct spelling, translate, transliterate
or normalize the subqueries. Reuse the original wording and abbreviations, only
moving or repeating shared terms as needed to make each part self-contained."""
_PART = {"type": "object", "additionalProperties": False, "required": ["question", "route"],
         "properties": {"question": {"type": "string"},
                        "route": {"type": "string", "enum": ["tariff", "general"]}}}
_PLAN = {"type": "object", "additionalProperties": False, "required": ["question", "subqueries"],
         "properties": {"question": {"type": "string"},
                        "subqueries": {"type": "array", "items": _PART, "minItems": 1, "maxItems": MAX_PARTS}}}


# Digits in service names are not amounts. Match whole names, never bare 3 or 2.
_SERVICES = (
    (re.compile(r"\b3[ -]?(?:d[ -]?secure|ds|дс)\b", re.I), "3DS"),
    (re.compile(r"\bp2p\b", re.I), "P2P"),
)


def protected(text):
    for pattern, _ in _SERVICES:
        text = pattern.sub(" ", text)
    return set(re.findall(r"\d+(?:[.,]\d+)*|[%$€₽]|\b(?:MDL|EUR|USD|RON|RUB|GBP|UAH)\b", text.upper()))


def check_values(original, candidate):
    removed, added = original - candidate, candidate - original
    if removed or added:
        details = []
        if removed:
            details.append("пропущено " + ", ".join(sorted(removed)))
        if added:
            details.append("добавлено " + ", ".join(sorted(added)))
        raise ValueError("Изменены числа или валюты (" + ", ".join(details) + ")")


def validate_plan(original, plan, normalize):
    question = plan["question"].strip() if normalize else original
    parts = plan["subqueries"]
    if not question or len(question) > 2 * len(original) + 80 or not 1 <= len(parts) <= MAX_PARTS:
        raise ValueError("Пустой или слишком длинный вопрос либо неверное число подвопросов")
    check_values(protected(original), protected(question))
    # A service heading applies to the whole query. Restore it when omitted by the model.
    headings = [(pattern, name) for pattern, name in _SERVICES if pattern.match(original.lstrip())]
    for pattern, name in headings:
        if not pattern.search(question):
            question = f"{name} · {question}"
    seen = set()
    for part in parts:
        text = question if len(parts) == 1 else part["question"].strip()
        if not text or len(text) > 2 * len(original) + 80:
            raise ValueError("Пустой или слишком длинный подвопрос")
        for pattern, name in headings:
            if not pattern.search(text):
                text = f"{name} · {text}"
        key = " ".join(text.casefold().split())
        if key in seen:
            raise ValueError("Повторяющийся подвопрос")
        if part["route"] not in ("tariff", "general"):
            raise ValueError("Неизвестный маршрут подвопроса")
        seen.add(key)
        part["question"] = text
    check_values(protected(question), set().union(*(protected(p["question"]) for p in parts)))
    return {"question": question, "subqueries": parts}


def plan_batch(database, inputs, *, normalize, cache_only, errors=None):
    model = os.getenv("OPENAI_ROUTER_MODEL") or os.getenv("OPENAI_CHAT_MODEL") or "gpt-4.1-mini"
    prompt = _INSTRUCTIONS + (_CORRECT if normalize else _RAW)
    stage = "normalize_decompose_router" if normalize else "decompose_router"
    version = model + ":" + sha256(prompt.encode()).hexdigest()
    plans = {}
    with _LOCK, database.connect() as db:
        for key, text in inputs.items():
            row = db.execute("""SELECT output_text FROM question_processing
                WHERE question_id=? AND stage=? AND input_text=? AND version=?""",
                             (key, stage, text, version)).fetchone()
            if row:
                plans[key] = json.loads(row[0])
        missing = [k for k in inputs if k not in plans]
        if cache_only or not missing:
            return plans
        positions = {str(i): inputs[k] for i, k in enumerate(missing)}
        schema = {"type": "object", "additionalProperties": False,
                  "properties": dict.fromkeys(positions, _PLAN), "required": list(positions)}
        try:
            response = structured_response(positions, model, prompt, schema)
        except Exception as exc:
            raise RouterError(f"Ошибка декомпозиции ({model}, {type(exc).__name__}).") from exc
        invalid = {}
        for i, key in enumerate(missing):
            try:
                plan = validate_plan(inputs[key], response[str(i)], normalize)
            except (AttributeError, ValueError, KeyError, TypeError) as exc:
                invalid[key] = str(exc) if isinstance(exc, ValueError) else "Неверный формат ответа модели"
                continue
            plans[key] = plan
            db.execute("""INSERT OR IGNORE INTO question_processing
                (question_id,stage,input_text,version,output_text) VALUES (?,?,?,?,?)""",
                       (key, stage, inputs[key], version, json.dumps(plan, ensure_ascii=False)))
    if invalid and errors is None:
        raise RouterError("; ".join(f"{k} — {v}" for k, v in invalid.items()))
    if errors is not None:
        errors.update(invalid)
    return plans


def balanced_merge(lists, limit=10):
    """Give each active branch one unique hit per round, in plan order."""
    branches = [iter(ranking) for ranking in lists]
    selected = {}
    while branches and len(selected) < limit:
        active = []
        for branch in branches:
            for hit in branch:
                cid = hit["chunk"]["id"]
                if cid not in selected:
                    selected[cid] = hit
                    active.append(branch)
                    break
            if len(selected) >= limit:
                break
        branches = active
    return list(selected.values())


def rank_parts(parts, search, key, reranker, limit):
    search.prefetch_embeddings([p["question"] for p in parts], [key] * len(parts))
    rankings = []
    for part in parts:
        text = part["question"]
        use_bge = part["route"] == "general"
        hits = search(text, "paragraph", "hybrid_stanza_llm", question_id=key,
                      limit=20 if use_bge else limit, rrf_k=1)
        rankings.append(reranker.rank(text, hits, limit) if use_bge else hits[:limit])
    return rankings


def grade_parts(case, strategy, rankings, grade):
    metrics = grade(case, strategy, balanced_merge(rankings))
    # Evidence is labelled for the original question, not individual intents.
    groups = [ranking[:5] for ranking in rankings]
    covered = set()
    evidence = []
    for group in groups:
        result = grade(case, strategy, group)
        found = set(range(1, len(case["evidence"]) + 1)) - set(result["missing_evidence_ids"])
        covered.update(found)
        evidence.append(sorted(found))
    metrics.update(complete_per_subquery=len(covered) == len(case["evidence"]),
                   branch_evidence=evidence,
                   branch_ids=[[h["chunk"]["id"] for h in g] for g in groups])
    return metrics


def evaluate_plans(cases, inputs, mode, search, statistics, reranker, grade, *, cache_only):
    errors = {}
    plans = plan_batch(search.database, inputs, normalize=mode == "corrected_split",
                       cache_only=cache_only, errors=errors)
    results = {key: {"error": message, "question": inputs[key]} for key, message in errors.items()}
    method, strategy = "hybrid_stanza_llm", "paragraph"
    for key, plan in plans.items():
        parts = plan["subqueries"]
        depth = 20 if any(p["route"] == "general" for p in parts) else 0
        base = statistics.key(search.qdrant_url, search.collections[strategy], strategy, method,
                              search.embedding_model, search.dimensions, 1, depth)
        fingerprint = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        settings = json.dumps(dict(json.loads(base), decomposition=mode, merge="quota-v1",
                                   plan_hash=fingerprint), sort_keys=True)
        metrics = statistics.read(settings)[0].get(key)
        if metrics is None:
            if cache_only:
                continue
            rankings = rank_parts(parts, search, key, reranker, 10)
            metrics = grade_parts(cases[key], strategy, rankings, grade)
            statistics.save(settings, key, metrics)
        results[key] = dict(plan, metrics=metrics)
    return results
