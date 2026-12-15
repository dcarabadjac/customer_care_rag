"""Export parsed PDFs and report parser warnings."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from document_parser import DocumentParser, ParsedDocument, PdfParser, parse_document
from document_parser.jsonl import document_to_json
from document_parser.moldindconbank import MoldindconbankProfile

ROOT = Path(__file__).resolve().parent.parent


def iter_warnings(document: ParsedDocument):
    for page, grids in document.table_grids.items():
        for index, grid in grids.items():
            for warning in grid.warnings:
                yield f"Сетка · стр. {page}, таблица {index + 1}: {warning}"
    for warning in document.tariffs.warnings:
        yield f"Нормализация · {warning}"
    for record in document.tariffs.records:
        if record.unresolved_notes:
            numbers = ", ".join(record.unresolved_notes)
            yield f"Примечания · стр. {record.operation_ref.page}, {record.code}: не найдены {numbers}."


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data", help="Папка с исходными PDF")
    cli.add_argument("--output", type=Path, default=ROOT / "parsed/pages.jsonl", help="Выходной файл JSONL")
    cli.add_argument("--documents-output", type=Path, help="Полный экспорт для подготовки чанков")
    args = cli.parse_args()
    documents_output = args.documents_output or args.output.with_name("documents.jsonl")

    files = sorted(path for path in args.data.rglob("*")
                   if path.is_file() and path.suffix.lower() == ".pdf")
    if not files:
        cli.error(f"В {args.data} нет PDF.")
    if any(path.suffix.lower() != ".jsonl" for path in (args.output, documents_output)):
        cli.error("Выходные файлы должны иметь расширение .jsonl.")
    if args.output.resolve() == documents_output.resolve():
        cli.error("Укажите разные файлы для текста страниц и полного экспорта документов.")

    parser = DocumentParser([PdfParser(MoldindconbankProfile())])
    pages = warnings = 0
    pending = []
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        documents_output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as stream:
            pending.append((Path(stream.name), args.output))
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=documents_output.parent,
                                    delete=False) as document_stream:
                pending.append((Path(document_stream.name), documents_output))
                for path in files:
                    source = path.relative_to(args.data).as_posix()
                    try:
                        document = parse_document(path, parser=parser, source=source)
                    except Exception as error:
                        print(f"{source} · ошибка парсинга: {error}", file=sys.stderr)
                        return 1
                    document_stream.write(document_to_json(document) + "\n")
                    for entry in document.pages:
                        page = entry.page
                        row = {"source": entry.source, "page": page.number,
                               "text": page.text, "body_text": page.body_text}
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        pages += 1
                    for message in dict.fromkeys(iter_warnings(document)):
                        print(f"{source} · {message}", file=sys.stderr)
                        warnings += 1
        for temporary, output in pending:
            temporary.replace(output)
    except OSError as error:
        print(f"Ошибка экспорта: {error}", file=sys.stderr)
        return 1
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)

    print(f"PDF: {len(files)} · страниц: {pages} · предупреждений: {warnings}")
    print(args.output)
    print(documents_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
