"""Text-only chunking strategies."""

import re
from collections.abc import Iterable, Iterator
from textwrap import wrap

TEXT_STRATEGIES = ("paragraph", "sliding_window", "section")
SECTION_START = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.)]?|[IVXLCDM]+\.)\s+\D", re.IGNORECASE)


def _paragraph(text, max_chars):
    parts = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            parts.append(paragraph)
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            parts.extend(wrap(sentence, width=max_chars, break_on_hyphens=False))

    buffer = ""
    for part in parts:
        if buffer and len(buffer) + len(part) + 2 > max_chars:
            yield buffer
            buffer = ""
        buffer = f"{buffer}\n\n{part}" if buffer else part
    if buffer:
        yield buffer


def _sliding_window(text, max_chars, overlap_chars):
    text = " ".join(text.split())
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text) and text[end] != " ":
            boundary = text.rfind(" ", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        yield text[start:end].strip()
        if end == len(text):
            break
        start = max(start + 1, end - overlap_chars)
        if start > 0 and text[start - 1] != " ":
            boundary = text.find(" ", start, end)
            if boundary >= 0:
                start = boundary + 1


def section_page_parts(pages: Iterable[tuple[int, str]], max_chars: int) -> Iterator[tuple[str, list[int]]]:
    """Split one document into sections and retain the source pages of each part."""
    section = []
    for page, text in pages:
        for line in text.strip().splitlines():
            if SECTION_START.match(line) and any(content.strip() for content, _ in section):
                yield from _section_parts(section, max_chars)
                section = []
            section.append((line, page))
    yield from _section_parts(section, max_chars)


def _section_parts(lines, max_chars):
    content = "\n".join(line for line, _ in lines).strip()
    if not content:
        return
    heading = " ".join(content.splitlines()[0].split())
    prefix = ""
    if len(" ".join(content.split())) > max_chars and SECTION_START.match(heading):
        # Keep a short heading to identify later pieces of a long section.
        prefix = heading[: min(140, max_chars // 3)].strip()
        prefix = f"{prefix}\n\n" if prefix and len(prefix) + 2 < max_chars else ""

    # Paragraph wrapping changes whitespace only. Track the pages of the
    # characters it actually consumes, including when a long word is split.
    character_pages = [page for line, page in lines for char in line if not char.isspace()]
    offset = 0
    for part in _paragraph(content, max_chars - len(prefix)):
        end = offset + sum(not char.isspace() for char in part)
        source_pages = set(character_pages[offset:end])
        if prefix and not part.startswith(prefix.strip()):
            source_pages.add(character_pages[0])
            part = prefix + part
        yield part, sorted(source_pages)
        offset = end


def validate_text_options(strategy: str, max_chars: int, overlap_chars: int) -> None:
    if strategy not in TEXT_STRATEGIES:
        raise ValueError(f"Неизвестная стратегия: {strategy}. Доступны: {', '.join(TEXT_STRATEGIES)}.")
    if max_chars < 1:
        raise ValueError("max_chars должен быть положительным.")
    if strategy == "sliding_window" and not 0 <= overlap_chars < max_chars:
        raise ValueError("Для sliding_window требуется 0 <= overlap_chars < max_chars.")


def text_parts(text: str, strategy: str, max_chars: int, overlap_chars: int) -> Iterator[str]:
    if strategy == "sliding_window":
        yield from _sliding_window(text, max_chars, overlap_chars)
    elif strategy == "section":
        for part, _ in section_page_parts([(1, text)], max_chars):
            yield part
    else:
        yield from _paragraph(text, max_chars)
