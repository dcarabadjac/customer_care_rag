"""Export searchable chunks from a directory of PDFs."""

import argparse
import sys
from pathlib import Path

from pipeline import parse_source

from . import prepare_chunks, write_chunks_jsonl
from .text import TEXT_STRATEGIES, validate_text_options


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strategy", choices=TEXT_STRATEGIES, default="paragraph")
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--overlap-chars", type=int, default=200)
    args = parser.parse_args()
    try:
        validate_text_options(args.strategy, args.max_chars, args.overlap_chars)
    except ValueError as error:
        parser.error(str(error))
    output = args.output
    if output is None:
        suffix = "" if args.strategy == "paragraph" else f"-{args.strategy}"
        output = Path(f"parsed/chunks{suffix}.jsonl")

    files = sorted(p for p in args.data.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    if not files:
        parser.error(f"В {args.data} нет PDF.")

    def chunks():
        for path in files:
            source = path.relative_to(args.data).as_posix()
            result = prepare_chunks(
                parse_source(path, source=source), strategy=args.strategy,
                max_chars=args.max_chars, overlap_chars=args.overlap_chars,
            )
            for warning in result.warnings:
                print(f"{source}: {warning}", file=sys.stderr)
            yield from result.chunks

    count = write_chunks_jsonl(chunks(), output)
    print(f"PDF: {len(files)} | Чанков: {count} | {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
