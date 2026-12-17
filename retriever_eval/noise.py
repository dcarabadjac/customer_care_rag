"""One stable perturbation per evaluation ID. Never use evidence to rewrite a query."""
from hashlib import sha256
import re
import unicodedata

TRANSLIT = str.maketrans(dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "a b v g d e yo zh z i y k l m n o p r s t u f h ts ch sh sch ' y ' e yu ya".split(), strict=True)))
RULES = {
    "Разговорный стиль": {
        "care este tariful pentru": "cât mă costă", "care este": "care-i",
        "cum pot": "cum fac să", "сколько стоит": "скока стоит",
        "какой тариф": "что по тарифу", "как можно": "как мне",
        "что делать": "что мне делать-то", "сколько": "скока"},
    "Смешение языков": {
        "care este tariful pentru": "какой тариф за", "cum pot": "как могу",
        "care este": "какой", "pentru": "для", "тариф": "tarif",
        "комиссия": "comision", "как": "cum", "если": "dacă", "для": "pentru"},
    "Сокращения": {"pentru": "pt", "dacă": "dac", "care este": "care-i",
        "trebuie": "tre", "например": "напр", "можно": "можн", "сколько": "ск",
        "комиссия": "комис.", "тариф": "тар."},
}


def perturb(key, text, language):
    seed = int(sha256(key.encode()).hexdigest(), 16)
    variants = {}
    if language == "ro":
        variants["Без диакритики"] = "".join(c for c in unicodedata.normalize("NFD", text)
                                               if not unicodedata.combining(c))
    elif language == "ru":
        variants["Транслит"] = re.sub("[а-яё]+", lambda m: m[0].lower().translate(TRANSLIT), text, flags=re.I)
    for name, rules in RULES.items():
        for phrase, replacement in rules.items():
            result = re.sub(r"\b" + phrase + r"\b", replacement, text, count=1, flags=re.I)
            if result != text:
                variants[name] = result
                break
    words = list(re.finditer(r"\b[^\W\d_]{5,}\b", text))
    words = [w for w in words if w[0].islower() or w.start() == 0 and w[0].istitle()]
    if words:
        word = words[(seed // 31) % len(words)]
        i = word.start() + 1 + (seed // 71) % (len(word[0]) - 2)
        variants["Пропуск буквы"] = text[:i] + text[i+1:]
        variants["Перестановка букв"] = text[:i] + text[i:i+2][::-1] + text[i+2:]
    choices = [(name, value) for name, value in variants.items() if value != text]
    return choices[seed % len(choices)] if choices else ("Пунктуация", text.rstrip("?") + "???")


VARIANTS = {"base": "Основной", "ro_cyrillic": "RO Cyrillic", "ro_mixed": "RO Mixed Script"}
_RO = str.maketrans(dict(zip("aăâbcdefghiîjklmnopqrsșştțţuvwxyz",
                              "аэыбкдефгхиыжклмнопкрсшштццуввхиз", strict=True)))
_WORD = re.compile(r"\b[a-zăâîșțşţ]+\b", re.I)


def _cyrillic(word):
    # Approximate informal spelling with a Russian keyboard.
    text = word.lower()
    for src, dst in (("ch", "к"), ("gh", "г"), ("ea", "я"), ("ia", "я"),
                     ("iu", "ю"), ("x", "кс")):
        text = text.replace(src, dst)
    text = re.sub(r"c(?=[eiяю])", "ч", text)
    text = re.sub(r"g(?=[eiяю])", "дж", text)
    text = re.sub(r"(?<=[aeouăâî])i$", "й", text)
    if len(word) > 2 and word.lower() not in {"primi", "plăti", "folosi", "opri", "deveni", "reînnoi"}:
        text = re.sub(r"(?<=[бвгджзклмнпрстфхцчшbcdfghjklmnpqrstvwxz])i$", "ь", text)
    text = text.translate(_RO)
    return text.capitalize() if word[0].isupper() else text


def romanian_script(text, mixed=False):
    # Keep bank abbreviations, alphanumeric codes and capitalized names intact.
    words = [m for m in _WORD.finditer(text)
             if m[0].islower() or (m.start() == 0 and m[0].istitle())]
    if mixed:
        words = words[:max(1, (len(words) + 1) // 2)]
    for match in reversed(words):
        text = text[:match.start()] + _cyrillic(match[0]) + text[match.end():]
    return text


def dataset(cases, variant="base"):
    if variant not in VARIANTS:
        raise ValueError("Unknown variant")
    rows = {}
    for key, case in cases.items():
        if case.get("components"):
            continue  # Keep the original paired noise benchmark fixed.
        if variant == "base":
            kind, noisy = perturb(key, case["question"], case["language"])
        elif case["language"] == "ro":
            kind = VARIANTS[variant]
            noisy = romanian_script(case["question"], mixed=variant == "ro_mixed")
        else:
            continue
        rows[key] = dict(id=key, clean=case["question"], noisy=noisy, noise=kind,
                         language=case["language"], kind=case["kind"])
    return rows


def evaluate(cases, rows, ids, mode, search, statistics, reranker, grade, *, cache_only=False):
    """Use ordinary evaluation cache for clean text, isolate changed inputs by hash."""
    import json
    from .router import route_batch

    if mode not in ("clean", "noisy", "corrected"):
        raise ValueError("Unknown experiment")
    inputs = {key: rows[key]["clean" if mode == "clean" else "noisy"] for key in ids}
    routing = route_batch(search.database, inputs, normalize=mode == "corrected", cache_only=cache_only)
    queries = routing.get("questions", inputs)
    method = "hybrid_stanza_llm"
    strategy = "paragraph"
    results = {}
    pending = {}
    for key, query in queries.items():
        if key not in routing["routes"]:
            continue
        route = routing["routes"][key]
        depth = 20 if route == "general" else 0
        settings = statistics.key(search.qdrant_url, search.collections[strategy], strategy, method,
                                  search.embedding_model, search.dimensions, 1, depth)
        if query != cases[key]["question"]:
            settings = json.dumps(dict(json.loads(settings), query_hash=sha256(query.encode()).hexdigest()),
                                  sort_keys=True)
        metrics = statistics.read(settings)[0].get(key)
        if metrics is None and cache_only:
            continue
        results[key] = dict(question=query, route=route, metrics=metrics)
        if metrics is None:
            pending[key] = settings, depth
    if pending:
        search.prepare_batch({k: {"question": queries[k]} for k in pending}, list(pending), method)
    for key, (settings, depth) in pending.items():
        hits = search(queries[key], strategy, method, question_id=key, limit=depth or 10, rrf_k=1)
        if depth:
            hits = reranker.rank(queries[key], hits, 10)
        metrics = grade(cases[key], strategy, hits)
        statistics.save(settings, key, metrics)
        results[key]["metrics"] = metrics
    return results
