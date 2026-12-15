"""Extract numbered PDF notes from reading order inside table boundaries."""

import re

from .core import NoteBlock, NoteSection

MARKER = re.compile(r"^\((\d+)\)\s*(.*)")


def extract_note_block(page, tables, heading):
    candidates = [t for t in tables if t.bbox and t.kind in {"tariff", "notes"}]
    if not candidates:
        return None
    for table in candidates:
        left, top, right, bottom = table.bbox
        lines = page.crop(table.bbox).extract_text_lines(return_chars=False)
        start = next((i for i, line in enumerate(lines)
                      if heading.casefold() in line["text"].casefold()), None)
        if start is None and table.kind != "notes":
            continue
        body = lines[start + 1:] if start is not None else lines
        markers = []
        for i, line in enumerate(body):
            match = MARKER.match(line["text"].strip())
            if match and line["x0"] <= left + 30:
                markers.append((i, match[1], match[2]))
        if not markers:
            continue
        # Ignore blocks whose left-margin numbering is inconsistent.
        numbers = [int(number) for _, number, _ in markers]
        if numbers != list(range(numbers[0], numbers[-1] + 1)):
            continue
        sections = []
        for j, (index, number, first_text) in enumerate(markers):
            end = markers[j + 1][0] if j + 1 < len(markers) else len(body)
            segment = body[index:end]
            sections.append(NoteSection(
                number, "\n".join([first_text, *(line["text"] for line in segment[1:])]).strip(),
                (left, segment[0]["top"], right, segment[-1]["bottom"]),
            ))
        intro = body[:markers[0][0]]
        preamble = NoteSection(
            None, "\n".join(line["text"] for line in intro),
            (left, intro[0]["top"], right, intro[-1]["bottom"]),
        ) if intro else None
        return NoteBlock(
            heading if start is not None else None,
            (left, lines[start]["top"] if start is not None else top, right, bottom),
            preamble, tuple(sections),
        )
    return None
