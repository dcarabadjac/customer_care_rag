"""Document-level entry point for downstream pipelines."""

from dataclasses import dataclass
from pathlib import Path

from .core import DocumentPage, DocumentParser
from .pdf import PdfParser
from .tariffs import NormalizationResult, normalize_tariffs


@dataclass(frozen=True)
class ParsedDocument:
    source: str
    pages: tuple[DocumentPage, ...]
    tariffs: NormalizationResult


def parse_document(
    path: str | Path,
    *,
    parser: DocumentParser | None = None,
    source: str | None = None,
) -> ParsedDocument:
    """Parse one document and normalize its tariff tables using the parsed pages.

    Supply a configured parser to use a document profile or a different format.
    The source identifier defaults to the input filename.
    """
    path = Path(path)
    source_id = source or path.name
    if parser is None:
        parser = DocumentParser([PdfParser()])
    pages = tuple(parser.parse(path, source=source_id))
    return ParsedDocument(source_id, pages, normalize_tariffs(pages))
