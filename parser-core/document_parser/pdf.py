"""Generic digital PDF adapter with an optional extraction profile."""

from collections.abc import Iterator
from pathlib import Path

import pdfplumber
from pdfplumber.page import Page as PdfPage
from pdfplumber.table import Table as PdfTable

from .core import Cell, Page, Table
from .pdf_geometry import is_table_geometry, recover_fragmented_cells


class PdfProfile:
    def note_block(self, path: Path, page: PdfPage, tables: tuple[Table, ...]):
        return None

    def table_settings(self, path: Path) -> dict:
        return {}

    def process_table(self, path: Path, page: PdfPage, table: Table) -> Table:
        return table


class PdfParser:
    suffixes = frozenset({".pdf"})

    def __init__(self, profile: PdfProfile | None = None):
        self.profile = profile if profile is not None else PdfProfile()

    def parse(self, path: Path) -> Iterator[Page]:
        settings = self.profile.table_settings(path)
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                try:
                    clean = page.dedupe_chars()
                    detected = tuple(self._extract_table(table) for table in clean.find_tables(settings))
                    candidates = ()
                    if detected and any(not is_table_geometry(rect) for rect in clean.rects):
                        ruled_page = clean.filter(is_table_geometry)
                        candidates = tuple(
                            cell
                            for table in ruled_page.find_tables(settings)
                            for row in self._extract_table(table).rows
                            for cell in row
                            if cell is not None
                        )
                    processed = (
                        self.profile.process_table(
                            path, clean, recover_fragmented_cells(table, candidates) if candidates else table,
                        )
                        for table in detected
                    )
                    areas = tuple(processed)
                    note_block = self.profile.note_block(path, clean, areas)
                    tables = tuple(
                        table for table in areas
                        if table.kind in {"table", "tariff"} and self._has_tabular_content(table)
                    )
                    layout = clean.extract_text(layout=True) if tables else None
                    yield Page(
                        number=page.page_number,
                        text=clean.extract_text() or "",
                        tables=tables,
                        layout_text=layout.rstrip() if layout else None,
                        note_block=note_block,
                    )
                finally:
                    page.close()

    @staticmethod
    def _has_tabular_content(table: Table) -> bool:
        # Several stacked lines in a single column can be ordinary prose.
        return any(sum(bool(cell and cell.text.strip()) for cell in row) >= 2 for row in table.rows)

    @staticmethod
    def _extract_table(table: PdfTable) -> Table:
        rows = tuple(
            tuple(Cell(text, box) if box is not None else None for text, box in zip(values, row.cells))
            for values, row in zip(table.extract(), table.rows)
        )
        return Table(rows=rows, bbox=table.bbox)
