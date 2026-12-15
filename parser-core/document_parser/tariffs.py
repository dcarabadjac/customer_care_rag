"""Conservative normalization of parsed Moldindconbank tariff tables."""

from dataclasses import dataclass
import re
from typing import Iterable

from .core import DocumentPage
from .table_grid import is_commission_heading, tariff_header, tariff_pages

CODE = re.compile(r"([AB])(\d+)")
NOTE = re.compile(r"\((\d+)\)")


@dataclass(frozen=True)
class SourceRef:
    page: int
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class TariffNote:
    number: str
    text: str
    refs: tuple[SourceRef, ...]


@dataclass(frozen=True)
class TariffRecord:
    source: str
    table_id: str
    code: str
    operation: str
    package: str | None
    value: str | None
    operation_ref: SourceRef
    value_ref: SourceRef | None
    header_ref: SourceRef | None
    notes: tuple[TariffNote, ...]
    unresolved_notes: tuple[str, ...]
    applies_to_packages: tuple[str, ...] = ()
    section_ref: SourceRef | None = None


@dataclass(frozen=True)
class NormalizationResult:
    records: tuple[TariffRecord, ...]
    warnings: tuple[str, ...]


def _line(text):
    return " ".join(text.split())


def collect_tariff_notes(pages):
    """Join note text across pages with sequential markers and aligned margins."""
    collected = {}
    warnings = []
    previous = None
    for record in pages:
        page = record.page
        block = page.note_block
        if block is None:
            continue
        if block.heading is None and block.preamble:
            first = int(block.notes[0].number)
            if (
                previous and previous[0] == page.number - 1
                and previous[1] == first - 1
                and abs(previous[2] - block.bbox[0]) <= 5
            ):
                key = str(previous[1])
                note = collected[key]
                collected[key] = TariffNote(
                    key, _line(note.text + " " + block.preamble.text),
                    (*note.refs, SourceRef(page.number, block.preamble.bbox)),
                )
            else:
                warnings.append(f"Стр. {page.number}: начало блока примечаний требует сверки.")
        for section in block.notes:
            number = section.number
            collected[number] = TariffNote(
                number, _line(section.text), (SourceRef(page.number, section.bbox),),
            )
        previous = (page.number, int(block.notes[-1].number), block.bbox[0])
    return collected, warnings


def _grid_slots(grid):
    return {
        (row, column): cell
        for cell in grid.cells
        for row in range(cell.row, cell.row + cell.rowspan)
        for column in range(cell.column, cell.column + cell.colspan)
    }


def _operation_parts(grid, slots, code):
    """Yield distinct description/value combinations under one operation number."""
    context = None
    previous = None
    for row in range(code.row, code.row + code.rowspan):
        description = slots.get((row, 1))
        values = tuple(slots.get((row, column)) for column in range(2, len(grid.columns)))
        if description is None:
            if any(values):
                yield None, values, context
            continue
        if description.colspan > 1 and not any(value and value != description for value in values):
            context = description
            continue
        ends_with_colon = NOTE.sub("", description.text).rstrip(" ▪").endswith(":")
        if ends_with_colon and (row == code.row or not any(values)):
            context = description
        if (description, values) == previous:
            continue
        previous = description, values
        prefix = context if context != description else None
        yield description, values, prefix


def normalize_tariffs(records: Iterable[DocumentPage]) -> NormalizationResult:
    """Create package-level records from the same grid used for inspection."""
    pages = sorted(records, key=lambda record: record.page.number)
    if not pages:
        return NormalizationResult((), ())
    source = pages[0].source
    if any(record.source != source for record in pages):
        raise ValueError("Передайте страницы одного PDF.")
    if len({record.page.number for record in pages}) != len(pages):
        raise ValueError("Номера страниц должны быть уникальными.")

    notes, warnings = collect_tariff_notes(pages)
    normalized = []
    number = 0
    header_page = None
    headers = ()
    commission_section = None
    for record, grids in tariff_pages(pages):
        page = record.page
        for index, table in enumerate(page.tables):
            if table.kind not in {"tariff", "commission"}:
                continue
            grid = grids.get(index)
            shared = table.kind == "commission"
            if grid is None:
                problem = "не удалось определить три колонки комиссии" if shared else "не удалось подтвердить связь таблицы с заголовком пакетов"
                warnings.append(f"Стр. {page.number}: {problem}.")
                continue
            found_headers = tariff_header(table)
            if found_headers:
                header_page = page.number
                headers = found_headers[2:]
                number += 1
                commission_section = None
            table_id = f"{source}#{number}"
            slots = _grid_slots(grid)
            if shared:
                section = next((cell for cell in grid.cells if is_commission_heading(cell.text)), None)
                if section:
                    commission_section = SourceRef(page.number, section.bbox)
                if not headers:
                    warnings.append(f"Стр. {page.number}: не удалось определить пакеты для общих комиссий.")
            expected_values = 1 if shared else len(headers)
            codes = [c for c in grid.cells if c.column == 0 and CODE.fullmatch(c.text.strip())]
            represented = {c.text.strip() for c in codes}
            raw_codes = {
                cell.text.strip()
                for row in table.rows
                for cell in row
                if cell and cell.bbox and abs(cell.bbox[0] - table.bbox[0]) <= 3
                and CODE.fullmatch(cell.text.strip())
            }
            for missing in sorted(raw_codes - represented):
                warnings.append(f"Стр. {page.number}, {missing}: код операции вне логической сетки.")
            for code in codes:
                label = code.text.strip()
                parts = list(_operation_parts(grid, slots, code))
                for description, values, prefix in parts:
                    description_only = description is not None and description.description_only
                    if description is None or len(values) != expected_values or (not description_only and not all(values)):
                        if description is not None and not any(values) and any(
                            later_description is not None and later_prefix == description
                            and len(later_values) == expected_values and all(later_values)
                            for later_description, later_values, later_prefix in parts
                        ):
                            warnings.append(
                                f"Стр. {page.number}, {label}: в строке не найдено значение. "
                                "Описание предположительно служит заголовком группы и добавлено "
                                "к тарифным записям из подстрок."
                            )
                        else:
                            warnings.append(f"Стр. {page.number}, {label}: не определено описание или значение.")
                        continue
                    operation = _line(description.text)
                    if prefix:
                        operation = f"{_line(prefix.text)} — {operation}"
                    if description_only:
                        items = ((None, None),)
                    elif shared:
                        items = ((None, values[0]),)
                    else:
                        items = zip(headers, values)
                    for header, cell in items:
                        markers = tuple(dict.fromkeys(NOTE.findall(operation + (" " + cell.text if cell else ""))))
                        normalized.append(TariffRecord(
                            source=source,
                            table_id=f"{table_id}:B" if shared else table_id,
                            code=label,
                            operation=operation,
                            package=_line(header.text) if header else None,
                            value=_line(cell.text) if cell else None,
                            operation_ref=SourceRef(page.number, description.bbox),
                            value_ref=SourceRef(page.number, cell.bbox) if cell else None,
                            header_ref=SourceRef(header_page, header.bbox) if header else None,
                            notes=tuple(notes[m] for m in markers if m in notes),
                            unresolved_notes=tuple(m for m in markers if m not in notes),
                            applies_to_packages=tuple(_line(h.text) for h in headers) if shared and not description_only else (),
                            section_ref=commission_section if shared else None,
                        ))
                if not parts:
                    warnings.append(f"Стр. {page.number}, {label}: нет отдельного значения тарифа в сетке.")
    return NormalizationResult(tuple(normalized), tuple(warnings))
