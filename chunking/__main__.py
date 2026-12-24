"""Export searchable chunks from parsed documents."""

import argparse
import os
import sys
from pathlib import Path

from pipeline import read_parsed_documents

from . import prepare_chunks, write_chunks_jsonl
from .text import TEXT_STRATEGIES, validate_text_options


def print_warnings(heading, messages):
    if not messages:
        return
    use_color = sys.stderr.isatty() and "NO_COLOR" not in os.environ

    def styled(value, code):
        return f"\033[{code}m{value}\033[0m" if use_color else value

    by_source = {}
    for source, warning in messages:
        by_source.setdefault(source, []).append(warning)

    print(styled(heading, "1;38;5;208"), file=sys.stderr)
    for source, warnings in by_source.items():
        print(f"  {styled(source, '1;36')}", file=sys.stderr)
        for warning in warnings:
            print(f"    • {styled(warning, '38;5;208')}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("parsed/documents.jsonl"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strategy", choices=TEXT_STRATEGIES, default="paragraph")
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--overlap-chars", type=int, default=200)
    parser.add_argument("--semantic-threshold", type=float, default=0.78)
    args = parser.parse_args()
    try:
        validate_text_options(args.strategy, args.max_chars, args.overlap_chars)
        if not -1 <= args.semantic_threshold <= 1:
            raise ValueError("semantic-threshold должен быть от -1 до 1.")
    except ValueError as error:
        parser.error(str(error))
    output = args.output
    if output is None:
        suffix = "" if args.strategy == "paragraph" else f"-{args.strategy}"
        output = Path(f"parsed/chunks{suffix}.jsonl")

    if not args.input.is_file():
        parser.error(f"Нет {args.input}. Сначала запустите python -m parser_core.")
    if args.input.resolve() == output.resolve():
        parser.error("Выберите выходной файл, отличный от входного.")

    document_count = 0
    parser_warnings = []
    chunk_warnings = []

    def chunks():
        nonlocal document_count
        for document in read_parsed_documents(args.input):
            document_count += 1
            result = prepare_chunks(
                document, strategy=args.strategy,
                max_chars=args.max_chars, overlap_chars=args.overlap_chars, semantic_threshold=args.semantic_threshold,
            )
            inherited = set(document.tariffs.warnings)
            parser_warnings.extend((document.source, warning) for warning in dict.fromkeys(document.tariffs.warnings))
            chunk_warnings.extend((document.source, warning) for warning in result.warnings if warning not in inherited)
            yield from result.chunks

    try:
        count = write_chunks_jsonl(chunks(), output)
    except (OSError, ValueError) as error:
        print(f"Ошибка подготовки чанков: {error}", file=sys.stderr)
        return 1
    for heading, messages in (
        ("На этапе парсинга были обнаружены следующие предупреждения", parser_warnings),
        ("Предупреждения этапа чанкинга", chunk_warnings),
    ):
        print_warnings(heading, messages)
    print(f"Документов: {document_count} | Чанков: {count} | {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
