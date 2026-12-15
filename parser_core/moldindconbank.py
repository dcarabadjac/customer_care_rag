"""Extraction rules for the supplied Moldindconbank tariff PDFs."""

import re
from dataclasses import replace
from pathlib import Path

from pdfplumber.page import Page as PdfPage

from .core import Cell, Table
from .pdf import PdfProfile
from .pdf_notes import extract_note_block
from .table_grid import is_commission_heading

OPERATION = re.compile(r"[AB]\d+[a-z]?", re.IGNORECASE)
NOTE = re.compile(r"\(\d+\)")
CURRENCY = re.compile(r"(?<!\w)M\s+D\s+L(?!\w)")


def _clean_amount(text: str) -> str:
    # Apply digit repair only when the currency itself shows the glyph-spacing artifact.
    if not CURRENCY.search(text):
        return text
    text = CURRENCY.sub("MDL", text)
    return re.sub(
        r"\b(?:\d ){2,}\d(?= MDL\b)",
        lambda match: match.group().replace(" ", ""),
        text,
    )


class MoldindconbankProfile(PdfProfile):
    def text_page(self, page: PdfPage) -> PdfPage:
        words = page.extract_words(return_chars=True)
        drop = set()

        def exclude(word):
            drop.update(id(char) for char in word["chars"])

        headers = [word for word in words if word["top"] < page.height * 0.12]
        for word in words:
            text = word["text"].casefold()
            if text == "p-public":
                exclude(word)
            elif text == "p-" and word["top"] < page.height * 0.12:
                partner = next((other for other in headers
                                if other["text"].casefold() == "public"
                                and abs(other["top"] - word["top"]) <= 20
                                and abs(other["x0"] - word["x0"]) <= 30), None)
                if partner:
                    exclude(word)
                    exclude(partner)

        return page.filter(lambda obj: id(obj) not in drop) if drop else page

    def note_block(self, path, page, tables):
        return extract_note_block(page, tables, "Modul de aplicare a tarifelor, note:")

    def output_tables(self, tables, note_block):
        for table in tables:
            if table.kind != "tariff" or table.bbox is None:
                yield table
                continue
            left, top, right, bottom = table.bbox
            if note_block and top < note_block.bbox[1] <= bottom:
                bottom = note_block.bbox[1]
            rows = tuple(
                row for row in table.rows
                if any(cell and cell.bbox and cell.bbox[1] < bottom - 3 for cell in row)
            )
            section = next((
                (index, cell.bbox[1]) for index, row in enumerate(rows) for cell in row
                if cell and cell.bbox and is_commission_heading(cell.text)
            ), None)
            if section:
                index, border = section
                if index:
                    yield replace(table, rows=rows[:index], bbox=(left, top, right, border))
                yield replace(table, kind="commission", rows=rows[index:], bbox=(left, border, right, bottom))
                continue

            codes = {cell.text.strip()[0].upper() for row in rows for cell in row
                     if cell and OPERATION.fullmatch(cell.text.strip())}
            kind = "commission" if codes == {"B"} else table.kind
            yield replace(table, kind=kind, rows=rows, bbox=(left, top, right, bottom))

    def table_settings(self, path: Path) -> dict:
        if path.name.lower().startswith("tarife-") and "categoria-premium" in path.stem.lower():
            return {"snap_tolerance": 5, "join_tolerance": 5, "intersection_tolerance": 8}
        return {}

    def process_table(self, path: Path, page: PdfPage, table: Table) -> Table:
        if table.bbox and len(table.rows) == 1 and table.bbox[3] <= page.height * 0.1:
            if any(cell and re.sub(r"\s+", "", cell.text).casefold().startswith("p-public")
                   for cell in table.rows[0]):
                return replace(table, kind="header")

        if not path.name.lower().startswith("tarife-"):
            return table

        codes = {row[0].text.strip() for row in table.rows if row and row[0]}
        if not any(OPERATION.fullmatch(code) for code in codes):
            kind = "notes" if any(NOTE.fullmatch(code) for code in codes) else "other"
            return replace(table, kind=kind)

        rows = tuple(
            tuple(replace(cell, text=_clean_amount(cell.text)) if cell else None for cell in row)
            for row in table.rows
        )
        rows = self._recover_leading_code(page, table, rows)
        rows = self._mark_section_headings(page, table, rows)
        return replace(table, rows=rows, kind="tariff")

    @staticmethod
    def _mark_section_headings(page, table, rows):
        if table.bbox is None:
            return rows
        left, _, right, _ = table.bbox
        width = right - left
        marked = []
        for row in rows:
            items = [(i, cell) for i, cell in enumerate(row) if cell and cell.bbox and cell.text.strip()]
            if not items or len(items) > 2:
                marked.append(row)
                continue
            index, candidate = items[-1]
            has_label = len(items) == 2 and items[0][1].text.strip() in {"A", "B"}
            x0, _, x1, _ = candidate.bbox
            is_wide = x1 - x0 >= width * 0.75 and abs(x1 - right) <= 3
            if not is_wide or (len(items) == 2 and not has_label):
                marked.append(row)
                continue
            lines = page.crop(candidate.bbox).extract_text_lines(return_chars=False)
            centered = bool(lines) and all(
                abs((line["x0"] + line["x1"]) - (left + right)) <= width * 0.08
                for line in lines
            )
            if has_label or (centered and any(char.isalpha() for char in candidate.text)):
                candidate = replace(candidate, is_heading=True)
                row = (*row[:index], candidate, *row[index + 1:])
            marked.append(row)
        return tuple(marked)

    @staticmethod
    def _recover_leading_code(page, table, rows):
        # The first row of a continuation page can have text in an undetected code cell.
        first = rows[0]
        if len(rows) < 2 or len(first) < 2 or first[0] is not None or not rows[1]:
            return rows
        description = first[1]
        if table.bbox is None or description is None or description.bbox is None:
            return rows
        second_code = rows[1][0]
        if second_code is None or not OPERATION.fullmatch(second_code.text.strip()):
            return rows
        left, right = table.bbox[0], description.bbox[0]
        top, bottom = description.bbox[1], description.bbox[3]
        if right <= left:
            return rows
        box = (left, top, right, bottom)
        code = (page.crop(box).extract_text() or "").strip()
        following = second_code.text.strip()
        if not OPERATION.fullmatch(code) or code[0] != following[0]:
            return rows
        if not (code[1:].isdigit() and following[1:].isdigit() and int(code[1:]) + 1 == int(following[1:])):
            return rows
        return ((Cell(code, box, recovered=True), *first[1:]), *rows[1:])
