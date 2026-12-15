"""Compare tables from a parser export with independent visual extraction."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import subprocess
import sys
import tempfile
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROMPT = """Transcribe all data tables visible in this single PDF page image,
including table fragments that started on a previous page. Preserve table order
(top to bottom, then left to right), row and column order, and original language.
Include actual data tables in screenshots if legible. Exclude decorative boxes,
forms without tabular data, and standalone footnote blocks. Represent each table
as rows of cells. For merged cells put the original text only at the top-left
slot and use null for the other slots it covers. Use an empty string for a
visible blank cell and preserve explicit dashes verbatim. Do not infer missing
headings, values or illegible text. Use [illegible] for unreadable text. Return
an empty tables array if no data tables are visible."""

SCHEMA = {
    "type": "object",
    "properties": {
        "tables": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "array", "items": {"type": ["string", "null"]}},
            },
        },
    },
    "required": ["tables"],
    "additionalProperties": False,
}


def encode(value):
    return json.dumps(value, ensure_ascii=False)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def extract_tables(pdf, page, model, key):
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "page"
        subprocess.run(
            ["pdftoppm", "-f", str(page), "-l", str(page), "-r", "180",
             "-singlefile", "-png", str(pdf), str(prefix)],
            check=True,
            stderr=subprocess.PIPE,
        )
        image = base64.b64encode(prefix.with_suffix(".png").read_bytes()).decode("ascii")

    payload = {
        "model": model,
        "store": False,
        "input": [{"role": "user", "content": [
            {"type": "input_text", "text": PROMPT},
            {"type": "input_image", "image_url": f"data:image/png;base64,{image}", "detail": "high"},
        ]}],
        "text": {"format": {
            "type": "json_schema", "name": "page_tables", "strict": True, "schema": SCHEMA,
        }},
    }
    request = Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    if result["status"] != "completed":
        raise ValueError(f"LLM response status: {result['status']}")
    texts = [
        part["text"]
        for message in result["output"] if message["type"] == "message"
        for part in message["content"] if part["type"] == "output_text"
    ]
    if len(texts) != 1:
        raise ValueError("Expected a single JSON response from the model")
    return json.loads(texts[0])["tables"]


def table_lines(tables):
    for table_index, rows in enumerate(tables, start=1):
        yield f"--- table {table_index} ---"
        for row in rows:
            yield encode([
                " ".join(unicodedata.normalize("NFC", cell).split()) if cell is not None else None
                for cell in row
            ])


def load_baseline(data, documents):
    baseline = {}
    for document in read_jsonl(documents):
        source = document["source"]
        if source in baseline:
            raise ValueError(f"Duplicate document in parser export: {source}")
        baseline[source] = {
            entry["page"]["number"]: [
                [[cell["text"] if cell is not None else None for cell in row]
                 for row in table["rows"]]
                for table in entry["page"]["tables"]
            ]
            for entry in document["pages"]
        }
    files = {
        path.relative_to(data).as_posix(): path
        for path in sorted(data.rglob("*")) if path.is_file() and path.suffix.lower() == ".pdf"
    }
    if not files or files.keys() != baseline.keys():
        raise ValueError(f"PDFs and export differ: {sorted(files.keys() ^ baseline.keys())}")
    for source, path in files.items():
        info = subprocess.check_output(["pdfinfo", str(path)], text=True, env={**os.environ, "LC_ALL": "C"})
        pages = int(re.search(r"^Pages:\s+(\d+)$", info, re.MULTILINE)[1])
        if set(baseline[source]) != set(range(1, pages + 1)):
            raise ValueError(f"Parser export does not cover every page of {source}")
    return baseline, files


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--documents", type=Path, default=Path("parsed/documents.jsonl"))
    cli.add_argument("--out", type=Path, default=Path("parsed/table-audit"))
    cli.add_argument("--model", default=os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"))
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--offline", action="store_true", help="Compare cached results without API calls")
    args = cli.parse_args()

    if args.workers < 1:
        cli.error("--workers must be positive")

    baseline, files = load_baseline(args.data, args.documents)
    args.out.mkdir(parents=True, exist_ok=True)
    llm_path = args.out / "llm.jsonl"
    cached = {
        (row["source"], row["page"], row["fingerprint"]): row["tables"]
        for row in read_jsonl(llm_path)
    } if llm_path.exists() else {}
    key = os.getenv("OPENAI_API_KEY")
    if not key and not args.offline:
        cli.error("Set OPENAI_API_KEY or use --offline")

    totals = {"pages": 0, "parser_tables": 0, "llm_tables": 0, "compared": 0, "different": 0}
    fingerprints = {
        source: hashlib.sha256(pdf.read_bytes() + encode([args.model, PROMPT, SCHEMA]).encode()).hexdigest()
        for source, pdf in files.items()
    }
    errors = []
    if not args.offline:
        pending = [
            (source, page, fingerprints[source])
            for source in files for page in sorted(baseline[source])
            if (source, page, fingerprints[source]) not in cached
        ]
        with ThreadPoolExecutor(max_workers=args.workers) as pool, llm_path.open("a", encoding="utf-8") as output:
            for start in range(0, len(pending), args.workers):
                batch = pending[start:start + args.workers]
                print(f"Visual audit: {start + 1}–{start + len(batch)} / {len(pending)}", file=sys.stderr, flush=True)
                tasks = [
                    pool.submit(extract_tables, files[source], page, args.model, key)
                    for source, page, _ in batch
                ]
                fatal = False
                for (source, page, fingerprint), task in zip(batch, tasks):
                    try:
                        tables = task.result()
                    except HTTPError as exc:
                        try:
                            error_code = json.load(exc).get("error", {}).get("code")
                        except (ValueError, AttributeError):
                            error_code = None
                        errors.append(f"{source} · {page}: OpenAI HTTP {exc.code} ({error_code})")
                        fatal |= exc.code in {400, 401, 403, 404} or error_code == "insufficient_quota"
                    except URLError as exc:
                        errors.append(f"{source} · {page}: {exc}")
                        fatal |= isinstance(exc.reason, ssl.SSLCertVerificationError)
                    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                        errors.append(f"{source} · {page}: {exc}")
                    else:
                        cached[source, page, fingerprint] = tables
                        output.write(encode({
                            "source": source, "page": page, "fingerprint": fingerprint, "tables": tables,
                        }) + "\n")
                        output.flush()
                if fatal:
                    break

    with (args.out / "parser.jsonl").open("w", encoding="utf-8") as parser_output, \
            (args.out / "diff.jsonl").open("w", encoding="utf-8") as report:
        for source, pages in baseline.items():
            for page, current in sorted(pages.items()):
                record = {"source": source, "page": page}
                totals["pages"] += 1
                totals["parser_tables"] += len(current)
                parser_output.write(encode({**record, "tables": current}) + "\n")
                visual = cached.get((source, page, fingerprints[source]))
                if visual is None:
                    report.write(encode({**record, "status": "pending", "parser_tables": len(current)}) + "\n")
                    continue
                changes = list(difflib.unified_diff(
                    list(table_lines(current)), list(table_lines(visual)),
                    fromfile="parser", tofile="llm", lineterm="",
                ))
                totals["compared"] += 1
                totals["llm_tables"] += len(visual)
                totals["different"] += bool(changes)
                report.write(encode({
                    **record, "status": "different" if changes else "match",
                    "parser_tables": len(current), "llm_tables": len(visual), "diff": changes,
                }) + "\n")

    totals["pending"] = totals["pages"] - totals["compared"]
    print(encode(totals))
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
