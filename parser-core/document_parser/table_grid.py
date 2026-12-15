"""Logical tariff columns and explicit spans, derived from PDF cell geometry."""

from collections import Counter
from dataclasses import dataclass, replace
import re
from typing import Iterable

from .core import Box, Cell, DocumentPage, Table

TOLERANCE = 3
OPERATION = re.compile(r"([AB])(\d+)")


@dataclass(frozen=True)
class GridCell:
    row: int
    column: int
    rowspan: int
    colspan: int
    text: str
    bbox: Box
    recovered: bool
    description_only: bool = False
    is_heading: bool = False


@dataclass(frozen=True)
class TableGrid:
    columns: tuple[str, ...]
    row_count: int
    cells: tuple[GridCell, ...]
    warnings: tuple[str, ...]


def _near(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE


def tariff_header(table: Table) -> tuple[Cell, ...]:
    for row in table.rows:
        cells = tuple(c for c in row if c and c.bbox and c.text.strip())
        if len(cells) >= 3 and cells[0].text.strip() == "Nr." and "Pachet" in cells[1].text:
            return cells
    return ()


def _raw_cells(table: Table) -> list[Cell]:
    return sorted(
        {c for row in table.rows for c in row if c and c.bbox and c.text.strip()},
        key=lambda c: (c.bbox[1], c.bbox[0]),
    )


def is_commission_heading(text: str) -> bool:
    return bool(re.match(r"^(?:B\s+)?Comisioane pentru operațiuni\b", " ".join(text.split()), re.IGNORECASE))


def _commission_edges(cells, left, right):
    # Require repeated code, description and amount boundaries.
    samples = Counter()
    for code in cells:
        if not re.fullmatch(r"B\d+", code.text.strip()) or not _near(code.bbox[0], left):
            continue
        split, top = code.bbox[2], code.bbox[1]
        for label in cells:
            x0, label_top, x1, _ = label.bbox
            if not (_near(x0, split) and _near(label_top, top) and split + 3 < x1 < right - 3):
                continue
            if any(_near(c.bbox[0], x1) and _near(c.bbox[2], right)
                   and c.bbox[1] <= top + 1 < c.bbox[3] for c in cells):
                samples[round(split), round(x1)] += 1
    layout, count = samples.most_common(1)[0] if samples else (None, 0)
    return (left, *layout, right) if count >= 2 else None


def _axis_index(coordinates, value, tolerance=TOLERANCE):
    index = min(range(len(coordinates)), key=lambda i: abs(coordinates[i] - value))
    return index if abs(coordinates[index] - value) <= tolerance else None


def _build_grid(table: Table, names, edges) -> TableGrid:
    raw = _raw_cells(table)
    ys = []
    for y in sorted({c.bbox[i] for c in raw for i in (1, 3)}):
        if not ys or abs(y - ys[-1]) > 1:
            ys.append(y)

    placed = []
    occupied = set()
    warnings = []
    for source in raw:
        x0, y0, x1, y1 = source.bbox
        row, end_row = (_axis_index(ys, y, tolerance=1) for y in (y0, y1))
        column, end_column = (_axis_index(edges, x) for x in (x0, x1))
        if source.is_heading:
            has_label = any(
                other.text.strip() in {"A", "B"} and _near(other.bbox[0], edges[0])
                and _near(other.bbox[1], y0) and _near(other.bbox[3], y1)
                for other in raw if other != source
            )
            column, end_column = int(has_label), len(names)
        if None in (row, end_row, column, end_column) or end_column <= column or end_row <= row:
            warnings.append(f"Ячейка вне логической сетки: {' '.join(source.text.split())[:100]}")
            continue
        slots = {(r, c) for r in range(row, end_row) for c in range(column, end_column)}
        if occupied.intersection(slots):
            warnings.append(f"Пересечение ячеек: {' '.join(source.text.split())[:100]}")
            continue
        occupied.update(slots)
        placed.append(GridCell(row, column, end_row - row, end_column - column,
                               source.text, source.bbox, source.recovered, is_heading=source.is_heading))
    # A full-width description that covers exactly the coded row has no
    # separate value cells. Keep the physical box for source inspection.
    operations = {(cell.row, cell.rowspan) for cell in placed
                  if cell.column == 0 and OPERATION.fullmatch(cell.text.strip())}
    placed = [
        replace(cell, colspan=1, description_only=True)
        if not cell.is_heading and cell.column == 1 and cell.colspan == len(names) - 1
        and (cell.row, cell.rowspan) in operations
        else cell
        for cell in placed
    ]
    return TableGrid(names, max(0, len(ys) - 1), tuple(placed), tuple(warnings))


def _operation_codes(table):
    return [match.groups() for cell in _raw_cells(table)
            if _near(cell.bbox[0], table.bbox[0])
            and (match := OPERATION.fullmatch(cell.text.strip()))]


def tariff_pages(records: Iterable[DocumentPage]):
    """Yield each page and its grids keyed by zero-based table index."""
    previous = None
    source = None
    for record in records:
        if source is not None and source != record.source:
            raise ValueError("Передайте страницы одного PDF.")
        source = record.source
        page = record.page
        grids = {}
        for index, table in enumerate(page.tables):
            if table.bbox is None:
                continue
            if table.kind == "commission":
                left, _, right, _ = table.bbox
                edges = _commission_edges(_raw_cells(table), left, right)
                if edges:
                    grids[index] = _build_grid(table, ("code", "operation", "commission"), edges)
                continue
            if table.kind != "tariff":
                continue
            headers = tariff_header(table)
            if not headers and previous is not None:
                previous_page, previous_table, candidates = previous
                before, after = _operation_codes(previous_table), _operation_codes(table)
                if (
                    before and after
                    and after[0] == (before[-1][0], str(int(before[-1][1]) + 1))
                    and page.number == previous_page + 1
                    and abs(table.bbox[0] - previous_table.bbox[0]) <= 3
                    and abs(table.bbox[2] - previous_table.bbox[2]) <= 10
                    and any(_near(c.bbox[0], candidates[1].bbox[0]) for c in _raw_cells(table))
                ):
                    headers = candidates
            if headers:
                names = tuple(" ".join(header.text.split()) for header in headers)
                edges = [table.bbox[0], *(header.bbox[2] for header in headers[:-1]), table.bbox[2]]
                grids[index] = _build_grid(table, names, edges)
                previous = page.number, table, headers
        yield record, grids
