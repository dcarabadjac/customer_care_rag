"""Serialize parser output at the boundary between parsing and ingestion."""

import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

from .core import Cell, DocumentPage, NoteBlock, NoteSection, Page, Table
from .pipeline import ParsedDocument
from .tariffs import NormalizationResult, SourceRef, TariffNote, TariffRecord

SCHEMA_VERSION = 1


def document_to_json(document: ParsedDocument) -> str:
    return json.dumps({"schema_version": SCHEMA_VERSION, **asdict(document)}, ensure_ascii=False)


def _cell(data):
    box = data["bbox"]
    return Cell(**{**data, "bbox": tuple(box) if box is not None else None})


def _table(data):
    return Table(
        rows=tuple(tuple(_cell(cell) if cell is not None else None for cell in row) for row in data["rows"]),
        bbox=tuple(data["bbox"]) if data["bbox"] is not None else None,
        kind=data["kind"],
    )


def _section(data):
    return NoteSection(data["number"], data["text"], tuple(data["bbox"]))


def _page(data):
    block = data["note_block"]
    notes = None if block is None else NoteBlock(
        block["heading"], tuple(block["bbox"]),
        _section(block["preamble"]) if block["preamble"] is not None else None,
        tuple(_section(section) for section in block["notes"]),
    )
    return Page(**{**data, "tables": tuple(_table(table) for table in data["tables"]), "note_block": notes})


def _ref(data):
    return SourceRef(data["page"], tuple(data["bbox"])) if data is not None else None


def _tariff(data):
    fields = ("operation_ref", "value_ref", "header_ref", "section_ref")
    return TariffRecord(**{
        **data,
        **{field: _ref(data[field]) for field in fields},
        "notes": tuple(
            TariffNote(note["number"], note["text"], tuple(_ref(ref) for ref in note["refs"]))
            for note in data["notes"]
        ),
        "applies_to_packages": tuple(data["applies_to_packages"]),
        "unresolved_notes": tuple(data["unresolved_notes"]),
    })


def read_parsed_documents(path: str | Path) -> Iterator[ParsedDocument]:
    """Load a complete parser export without reading the source PDFs."""
    path = Path(path)
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if data["schema_version"] != SCHEMA_VERSION:
                    raise ValueError(f"Версия экспорта должна быть {SCHEMA_VERSION}.")
                records = tuple(DocumentPage(entry["source"], _page(entry["page"])) for entry in data["pages"])
                tariffs = data["tariffs"]
                document = ParsedDocument(
                    data["source"], records,
                    NormalizationResult(tuple(_tariff(record) for record in tariffs["records"]),
                                        tuple(tariffs["warnings"])),
                )
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{path}, строка {line_number}: {error}") from error
            count += 1
            yield document
    if not count:
        raise ValueError(f"{path}: нет экспортированных документов.")
