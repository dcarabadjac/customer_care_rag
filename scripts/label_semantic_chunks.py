"""Map existing evidence quotations to semantic chunks using exact normalized text."""
import argparse
import collections
import json
from pathlib import Path
import unicodedata


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold()
                    .translate(str.maketrans("şţ", "șț")).split())


def label(case, chunks):
    found = {}
    existing = {(item["id"], eid) for group in case["expected_chunks"].values()
                for item in group for eid in item["evidence_ids"]}
    for eid, evidence in enumerate(case["evidence"], 1):
        for chunk in chunks:
            meta = chunk["metadata"]
            if not set(meta["pages"]).intersection(case["expected_pages"]):
                continue
            if meta["kind"] != case["kind"] and (chunk["id"], eid) not in existing:
                continue
            if normalize(evidence) not in normalize(chunk["embedding_text"]):
                continue
            entry = found.setdefault(chunk["id"], {"id": chunk["id"], "pages": meta["pages"], "evidence_ids": []})
            entry["evidence_ids"].append(eid)
    covered = {e for item in found.values() for e in item["evidence_ids"]}
    return list(found.values()), sorted(set(range(1, len(case["evidence"]) + 1)) - covered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("eval/multi_evidence/pilot_ro.jsonl"))
    parser.add_argument("--chunks", type=Path, default=Path("parsed/chunks-semantic.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    chunks = collections.defaultdict(list)
    for chunk in map(json.loads, args.chunks.read_text().splitlines()):
        chunks[chunk["metadata"]["source"]].append(chunk)
    cases = list(map(json.loads, args.cases.read_text().splitlines()))
    errors = []
    for case in cases:
        labels, missing = label(case, chunks[case["expected_document"]])
        if missing:
            errors.append((case["id"], missing))
        case["expected_chunks"]["semantic"] = labels
    if errors:
        parser.error(f"Не найдены точные совпадения: {errors}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    print(f"Размечено {len(cases)} вопросов, {sum(len(c['expected_chunks']['semantic']) for c in cases)} чанков.")


if __name__ == "__main__":
    main()
