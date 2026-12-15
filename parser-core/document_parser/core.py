"""Format-neutral records and parser selection."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Protocol

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Cell:
    text: str
    bbox: Box | None = None
    recovered: bool = False
    is_heading: bool = False


@dataclass(frozen=True)
class Table:
    rows: tuple[tuple[Cell | None, ...], ...]
    bbox: Box | None = None
    kind: str = "table"


@dataclass(frozen=True)
class NoteSection:
    number: str | None
    text: str
    bbox: Box


@dataclass(frozen=True)
class NoteBlock:
    heading: str | None
    bbox: Box
    preamble: NoteSection | None
    notes: tuple[NoteSection, ...]


@dataclass(frozen=True)
class Page:
    number: int
    text: str
    tables: tuple[Table, ...] = ()
    layout_text: str | None = None
    note_block: NoteBlock | None = None
    body_text: str | None = None


@dataclass(frozen=True)
class DocumentPage:
    source: str
    page: Page


class Parser(Protocol):
    suffixes: frozenset[str]

    def parse(self, path: Path) -> Iterator[Page]: ...


class DocumentParser:
    def __init__(self, parsers: Iterable[Parser]):
        self._parsers: dict[str, Parser] = {}
        for parser in parsers:
            for suffix in parser.suffixes:
                key = suffix.lower()
                if key in self._parsers:
                    raise ValueError(f"Парсер для {key} уже зарегистрирован.")
                self._parsers[key] = parser

    def supports(self, path: Path) -> bool:
        return path.suffix.lower() in self._parsers

    def parse(self, path: Path, *, source: str | None = None) -> Iterator[DocumentPage]:
        try:
            parser = self._parsers[path.suffix.lower()]
        except KeyError:
            raise ValueError(f"Формат не поддерживается: {path.name}") from None
        for page in parser.parse(path):
            yield DocumentPage(source or path.name, page)
