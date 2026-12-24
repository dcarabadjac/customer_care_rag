"""Independent subquery routing and balanced retrieval for the noise benchmark."""
from hashlib import sha256
import json
import os
import re
from threading import Lock

from .router import PROMPT, RouterError, router_model, structured_response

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
Each subquery must be understandable without the original question: replace
references such as "the application", "the card" or "the service" with the
specific product or object named in the original where relevant. For example,
when splitting a question about Google Pay transaction history, include "Google Pay"
in the history subquery. Do not attach one product to another product's subquery.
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
_ROMANIAN = """Correct noise, typos, shorthand and mixed scripts. Translate the entire
question and every subquery into natural Romanian with diacritics. Preserve the
original intent, product names, identifiers, negations, numbers, currencies and
conditions. Do not invent or answer anything. Translate the whole question before
splitting it. All subquestions must be in Romanian, self-contained and use the
same meaning as the original. Identify every independently answerable question,
including several coordinated clauses within one sentence or a single question
mark. Distinguish activation, effects of a change, and the procedure for changing
something when the user asks each of them. Write a separate subquestion for each
such requested fact even when they concern the same product or setting. Repeat
the relevant shared product, action and condition in each subquestion. Do not
assume that an action described in the context is also the method or location
for a different action; preserve uncertainty about how or where it is performed.
Do not split a single requested fact from its necessary qualifiers, thresholds, list of
currencies, or alternative conditions; do not invent new questions. When there
are more than five requested facts, combine closely related ones without omitting
any. Before returning, check that every requested fact is represented.
For example: "Dacă un client schimbă dispozitivul pentru aplicația bancară,
se activează automat accesul, rămâne activ dispozitivul vechi și cum se
înregistrează cel nou?" should produce three questions: whether access activates
automatically after changing devices; whether the old device remains active after
the change; and how to register the new device. Keep the banking application and
device-change context in each. These are questions, not statements of fact.
Split a comparison of Gold and Neon into separate
questions for Gold and Neon, retaining the shared category and operation. If Gold
and Neon are packages within the General category, retain those roles: do not
call Gold or Neon categories or turn General into a package."""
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

# Restore a single explicitly named product when a split part drops it. Do not
# guess which product applies when the original compares multiple products.
_PRODUCTS = tuple(re.compile(r"\b" + re.escape(name).replace(r"\ ", r"\s+") + r"\b", re.I)
                  for name in ("Google Pay", "Apple Pay", "Garmin Pay", "Priority Pass", "MICB Mobile Banking"))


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
    products = [match.group() for pattern in _PRODUCTS for match in [pattern.search(question)] if match]
    for part in parts:
        text = question if len(parts) == 1 else part["question"].strip()
        if not text or len(text) > 2 * len(original) + 80:
            raise ValueError("Пустой или слишком длинный подвопрос")
        for pattern, name in headings:
            if not pattern.search(text):
                text = f"{name} · {text}"
        if len(products) == 1 and not re.search(re.escape(products[0]), text, re.I):
            text = f"{products[0]} · {text}"
        key = " ".join(text.casefold().split())
        if key in seen:
            raise ValueError("Повторяющийся подвопрос")
        if part["route"] not in ("tariff", "general"):
            raise ValueError("Неизвестный маршрут подвопроса")
        seen.add(key)
        part["question"] = text
    check_values(protected(question), set().union(*(protected(p["question"]) for p in parts)))
    return {"question": question, "subqueries": parts}


def plan_batch(database, inputs, *, normalize, cache_only, errors=None, romanian=False):
    model = router_model()
    prompt = _INSTRUCTIONS + (_ROMANIAN if romanian else _CORRECT if normalize else _RAW)
    stage = "romanian_decompose_router" if romanian else "normalize_decompose_router" if normalize else "decompose_router"
    return _plan_batch(database, inputs, model=model, prompt=prompt, stage=stage,
                       normalize=normalize or romanian, cache_only=cache_only, errors=errors)


def _plan_batch(database, inputs, *, model, prompt, stage, normalize, cache_only, errors=None):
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


def rrf_merge(lists, limit=10, rrf_k=1):
    """Fuse branch rankings; a chunk contributes at most once per branch."""
    if rrf_k < 0:
        raise ValueError("rrf_k must not be negative")
    merged = {}
    for branch_index, ranking in enumerate(lists):
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            cid = hit["chunk"]["id"]
            if cid in seen:
                continue
            seen.add(cid)
            if cid not in merged:
                merged[cid] = {**hit, "merge_rrf_score": 0.0, "branch_ranks": {}}
            merged[cid]["merge_rrf_score"] += 1 / (rrf_k + rank)
            merged[cid]["branch_ranks"][str(branch_index + 1)] = rank
    return sorted(merged.values(), key=lambda hit: -hit["merge_rrf_score"])[:limit]


def rank_parts(parts, search, key, reranker, limit, *, bm25_preprocessing="current", traces=None, strategy="paragraph", method="hybrid_stanza_llm", rerank_mode="llm", candidate_limit=20, oracle_kind=None, rrf_k=1, hyde=False):
    vector_questions = [p["question"] for p in parts]
    if hyde and not method.startswith("bm25"):
        from .hyde import hypothetical
        vector_questions = [hypothetical(search.database, key, p["question"]) for p in parts]
    if not method.startswith("bm25"):
        search.prefetch_embeddings(vector_questions, [key] * len(parts))
    rankings = []
    for part, vector_question in zip(parts, vector_questions, strict=True):
        text = part["question"]
        use_bge = (rerank_mode == "on" or (rerank_mode == "llm" and part["route"] == "general")
                   or (rerank_mode == "oracle" and oracle_kind != "tariff"))
        options = {"bm25_preprocessing": bm25_preprocessing} if bm25_preprocessing != "current" and method in ("hybrid_stanza_llm", "bm25_stanza_llm") else {}
        trace = {} if traces is not None else None
        if trace is not None:
            options["trace"] = trace
        if hyde and not method.startswith("bm25"):
            options["vector_question"] = vector_question
            if trace is not None:
                trace["hyde"] = vector_question
        hits = search(text, strategy, method, question_id=key,
                      limit=candidate_limit if use_bge else limit, rrf_k=rrf_k, **options)
        result = reranker.rank(text, hits, limit) if use_bge else hits[:limit]
        rankings.append(result)
        if traces is not None:
            traces.append({**trace, "question": text, "route": part["route"],
                           "reranker_applied": use_bge, "final": result})
    return rankings


def grade_parts(case, strategy, rankings, grade):
    metrics = grade(case, strategy, rrf_merge(rankings, rrf_k=1))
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
        from .test_bm25_expansion import EXPERIMENT_PROMPT
        settings = json.dumps(dict(json.loads(base), decomposition=mode, merge="rrf-v1-k1",
                                   bm25_expansion=sha256(EXPERIMENT_PROMPT.encode()).hexdigest(),
                                   plan_hash=fingerprint), sort_keys=True)
        metrics = statistics.read(settings)[0].get(key)
        if metrics is None:
            if cache_only:
                continue
            rankings = rank_parts(parts, search, key, reranker, 10, bm25_preprocessing="experimental")
            metrics = grade_parts(cases[key], strategy, rankings, grade)
            statistics.save(settings, key, metrics)
        results[key] = dict(plan, metrics=metrics)
    return results
