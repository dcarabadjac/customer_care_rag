"""Recover cells fragmented by decorative filled rectangles."""

from dataclasses import replace

from .core import Cell

TOLERANCE = 2


def is_table_geometry(obj):
    # Thin filled rectangles can be actual rules. Broad fill-only objects
    # are shading or highlighting and should not supply cell boundaries.
    return (
        obj["object_type"] != "rect"
        or obj.get("stroke")
        or not obj.get("fill")
        or min(obj["width"], obj["height"]) <= 1.5
    )


def _inside(inner, outer):
    return all(inner[i] >= outer[i] - TOLERANCE for i in (0, 1)) and all(
        inner[i] <= outer[i] + TOLERANCE for i in (2, 3)
    )


def _text(text):
    return " ".join(text.split())


def recover_fragmented_cells(table, candidates):
    if table.bbox is None:
        return table
    rows = [list(row) for row in table.rows]
    for candidate in candidates:
        if not candidate.bbox or not candidate.text.strip() or not _inside(candidate.bbox, table.bbox):
            continue
        fragments = [
            (r, c, cell)
            for r, row in enumerate(rows)
            for c, cell in enumerate(row)
            if cell and cell.bbox and _inside(cell.bbox, candidate.bbox)
        ]
        content = [item for item in fragments if item[2].text.strip()]
        if len(content) < 2 or len({r for r, _, _ in content}) != len(content):
            continue
        if _text(" ".join(cell.text for _, _, cell in content)) != _text(candidate.text):
            continue
        # Preserve the original table geometry and replace only contained cells.
        anchor_row, anchor_column, _ = fragments[0]
        for r, c, _ in fragments:
            rows[r][c] = None
        rows[anchor_row][anchor_column] = Cell(candidate.text, candidate.bbox, recovered=True)
    return replace(table, rows=tuple(tuple(row) for row in rows))
