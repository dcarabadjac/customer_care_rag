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


def _fills_vertical_box(fragments, box):
    """Check that detected strips tile the candidate from top to bottom."""
    edges = sorted((cell.bbox for _, _, cell in fragments), key=lambda bbox: bbox[1])
    if len(edges) < 2:
        return False
    if any(abs(edge[i] - box[i]) > TOLERANCE for edge in edges for i in (0, 2)):
        return False
    if abs(edges[0][1] - box[1]) > TOLERANCE or abs(edges[-1][3] - box[3]) > TOLERANCE:
        return False
    return all(abs(previous[3] - following[1]) <= TOLERANCE
               for previous, following in zip(edges, edges[1:]))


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
        if not content or len({r for r, _, _ in content}) != len(content):
            continue
        if len(content) == 1:
            if len({r for r, _, _ in fragments}) < 2 or not _fills_vertical_box(fragments, candidate.bbox):
                continue
        elif any(_text(cell.text) in {"-", "–", "—"} for _, _, cell in content):
            # A printed dash is a value. Do not absorb it into another value.
            continue
        if _text(" ".join(cell.text for _, _, cell in content)) != _text(candidate.text):
            continue
        # Preserve the original table geometry and replace only contained cells.
        anchor_row, anchor_column, _ = fragments[0]
        for r, c, _ in fragments:
            rows[r][c] = None
        rows[anchor_row][anchor_column] = Cell(candidate.text, candidate.bbox, recovered=True)
    return replace(table, rows=tuple(tuple(row) for row in rows))
