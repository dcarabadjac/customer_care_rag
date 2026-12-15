"""Export searchable chunks from parsed documents."""

import argparse
import sys
from pathlib import Path

from pipeline import read_parsed_documents

from . import prepare_chunks, write_chunks_jsonl
from .text import TEXT_STRATEGIES, validate_text_options


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("parsed/documents.jsonl"))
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

    if not args.input.is_file():
        parser.error(f"Нет {args.input}. Сначала запустите python parser-core/main.py.")
    if args.input.resolve() == output.resolve():
        parser.error("Выберите выходной файл, отличный от входного.")

    document_count = 0

    def chunks():
        nonlocal document_count
        for document in read_parsed_documents(args.input):
            document_count += 1
            result = prepare_chunks(
                document, strategy=args.strategy,
                max_chars=args.max_chars, overlap_chars=args.overlap_chars,
            )
            for warning in result.warnings:
                print(f"{document.source}: {warning}", file=sys.stderr)
            yield from result.chunks

    try:
        count = write_chunks_jsonl(chunks(), output)
    except (OSError, ValueError) as error:
        print(f"Ошибка подготовки чанков: {error}", file=sys.stderr)
        return 1
    print(f"Документов: {document_count} | Чанков: {count} | {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
