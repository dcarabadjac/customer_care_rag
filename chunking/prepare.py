"""Turn parsed documents into search records before embedding."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from .text import SECTION_STRATEGIES, section_page_parts, text_parts, validate_text_options

if TYPE_CHECKING:
    from parser_core.core import Table
    from parser_core.pipeline import ParsedDocument
    from parser_core.tariffs import TariffRecord


@dataclass(frozen=True)
class Chunk:
    id: str
    embedding_text: str
    metadata: dict


@dataclass(frozen=True)
class ChunkResult:
    chunks: tuple[Chunk, ...]
    warnings: tuple[str, ...]


def _chunk(source, kind, anchor, text, pages, **metadata):
    identity = json.dumps([source, kind, anchor], ensure_ascii=False, separators=(",", ":"))
    chunk_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return Chunk(chunk_id, text, {"source": source, "kind": kind, "pages": pages, **metadata})


def _tariff_categories(document):
    pattern = re.compile(r"Pachet(?:ele)? din categoria\s+(?:«([^»]+)»|(Premium)\b)", re.IGNORECASE)
    text = document.pages[0].page.text if document.pages else ""
    return list(dict.fromkeys((match[1] or match[2]).strip() for match in pattern.finditer(text)))


def _tariff_chunk(record: "TariffRecord", categories, warnings):
    metadata = asdict(record)
    source = metadata.pop("source")
    refs = [record.operation_ref, record.value_ref, record.header_ref, record.section_ref]
    refs.extend(ref for note in record.notes for ref in note.refs)
    pages = sorted({ref.page for ref in refs if ref is not None})
    packages = (record.package,) if record.package else record.applies_to_packages
    label = "Comision" if record.package is None else "Valoare"
    package_text = f"Pachet: {', '.join(packages)}. " if packages else ""
    category_text = f"Categoria: {', '.join(categories)}. " if categories else ""
    text = f"{category_text}{package_text}{record.code}: {record.operation}"
    if record.value is not None:
        text += f"\n{label}: {record.value}"
    if record.notes:
        text += "\n" + "\n".join(f"Nota ({note.number}): {note.text}" for note in record.notes)
    if record.unresolved_notes:
        warning = (f"Стр. {record.operation_ref.page}, {record.code}: не найдены примечания "
                   + ", ".join(record.unresolved_notes) + ".")
        warnings.append(warning)
        metadata["warnings"] = [{
            "message": warning,
            "scope": "missing_note",
            "markers": [f"({number})" for number in record.unresolved_notes],
        }]
    anchor = (record.table_id, record.code, record.package, record.operation_ref.page,
              record.operation_ref.bbox, record.value_ref.bbox if record.value_ref else None)
    return _chunk(source, "tariff", anchor, text, pages, categories=categories, **metadata)


def _filled(row):
    return [cell for cell in row if cell is not None and cell.text.strip()]


def _scenario_chunks(source, page, index, table: "Table"):
    headings = [cell.text.strip() for cell in _filled(table.rows[0])]
    if len(headings) != 3 or headings[0].casefold() != "n/o" or "scenari" not in " ".join(headings).casefold():
        return None
    chunks = []
    for row_number, row in enumerate(table.rows[1:], 1):
        values = [cell.text.strip() for cell in _filled(row)]
        if not values:
            continue
        if len(values) == 3 and re.fullmatch(r"\d+[.)]?", values[0]):
            text = "\n".join(f"{key}: {value}" for key, value in zip(headings, values))
        elif len(values) == 1:
            text = values[0]
        else:
            return None
        chunks.append(_chunk(source, "table", (page, index, row_number), text, [page],
                             table_index=index, table_type="scenarios", row=row_number))
    return chunks


def _service_rows(table: "Table"):
    rows = []
    for row in table.rows:
        filled = _filled(row)
        if len(filled) != 2 or "\uf0d8" not in filled[1].text:
            return None
        label, items = filled
        rows.append((label.text.strip(), items.text.replace("\uf0d8", "•").strip()))
    return rows or None


def _ordinary_tables(document, warnings):
    chunks = []
    previous_group = None
    for item in document.pages:
        page = item.page
        for index, table in enumerate(page.tables):
            if table.kind != "table":
                continue
            scenario_chunks = _scenario_chunks(document.source, page.number, index, table)
            if scenario_chunks is not None:
                chunks.extend(scenario_chunks)
                previous_group = None
                continue
            services = _service_rows(table)
            if services:
                for row, (category, items) in enumerate(services):
                    pages = [page.number]
                    anchor = (page.number, index, row)
                    # A continued category begins with a conjunction on the next page.
                    if (row == 0 and previous_group and previous_group[0] == page.number - 1
                        and table.bbox and previous_group[1]
                        and all(abs(table.bbox[i] - previous_group[1][i]) <= 4 for i in (0, 2))
                        and category.casefold().startswith(("și ", "şi "))):
                        prior = chunks.pop()
                        category = f"{prior.metadata['category']} {category}"
                        items = f"{prior.metadata['items']}\n{items}"
                        pages = [*prior.metadata["pages"], page.number]
                        anchor = (*pages, index, row)
                    chunks.append(_chunk(document.source, "table", anchor, f"{category}\n{items}", pages,
                                         table_index=index, table_type="service_categories",
                                         category=category, items=items))
                previous_group = page.number, table.bbox
                continue

            previous_group = None
            raw_rows = [[cell.text if cell else None for cell in row] for row in table.rows]
            text = "\n".join(" | ".join(cell.text.strip() for cell in _filled(row)) for row in table.rows)
            warning = f"Стр. {page.number}, таблица {index + 1}: структура не определена; сохранён полный блок."
            if text.strip():
                chunks.append(_chunk(document.source, "table", (page.number, index), text, [page.number],
                                     table_index=index, table_type="unclassified", rows=raw_rows,
                                     warnings=[{"message": warning, "scope": "table"}]))
            warnings.append(warning)
    return chunks


def prepare_chunks(
    document: "ParsedDocument",
    *,
    strategy: str = "paragraph",
    max_chars: int = 1200,
    overlap_chars: int = 200,
    semantic_threshold: float = 0.78,
) -> ChunkResult:
    """Apply one text strategy while keeping table and tariff chunks fixed."""
    validate_text_options(strategy, max_chars, overlap_chars)
    text_settings = (strategy, max_chars, overlap_chars if strategy == "sliding_window" else 0)
    if strategy == "semantic":
        from .semantic import MODEL, REVISION
        if not -1 <= semantic_threshold <= 1:
            raise ValueError("semantic_threshold должен быть от -1 до 1.")
        text_settings = (*text_settings, MODEL, REVISION, semantic_threshold, "v1")
    warnings = list(document.tariffs.warnings)
    chunks = []
    section_pages = []
    semantic_heading = None
    for item in document.pages:
        page = item.page
        body = page.body_text
        if body is None and not page.tables and not page.note_block:
            body = page.text
        if body is None:
            warnings.append(f"Стр. {page.number}: текст вне таблиц недоступен.")
        if strategy in SECTION_STRATEGIES:
            section_pages.append((page.number, body or ""))
        elif strategy == "semantic":
            from .semantic import semantic_page_parts
            parts, semantic_heading = semantic_page_parts(
                body or "", max_chars, semantic_threshold, semantic_heading,
            )
            for index, text in enumerate(parts):
                chunks.append(_chunk(document.source, "text", (page.number, index, text_settings), text,
                                     [page.number], strategy=strategy))
        else:
            for index, text in enumerate(text_parts(body or "", strategy, max_chars, overlap_chars, semantic_threshold)):
                chunks.append(_chunk(document.source, "text", (page.number, index, text_settings), text,
                                     [page.number], strategy=strategy))
        if page.note_block and page.note_block.heading and page.note_block.preamble:
            for index, text in enumerate(text_parts(page.note_block.preamble.text, strategy, max_chars, overlap_chars, semantic_threshold)):
                chunks.append(_chunk(document.source, "text", (page.number, "tariff_rules", index, text_settings),
                                     text, [page.number], role="tariff_rules", strategy=strategy))
    if strategy in SECTION_STRATEGIES:
        sections = [
            _chunk(document.source, "text", ("document", index, text_settings), text, pages, strategy=strategy)
            for index, (text, pages) in enumerate(section_page_parts(
                section_pages, max_chars, include_parents=strategy == "section_with_parent",
            ))
        ]
        chunks = sections + chunks
    chunks.extend(_ordinary_tables(document, warnings))
    categories = _tariff_categories(document)
    for record in document.tariffs.records:
        chunks.append(_tariff_chunk(record, categories, warnings))
    return ChunkResult(tuple(chunks), tuple(dict.fromkeys(warnings)))
