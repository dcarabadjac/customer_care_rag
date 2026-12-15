"""Document-level entry point for downstream pipelines."""

from dataclasses import dataclass
from pathlib import Path

from .core import DocumentPage, DocumentParser
from .pdf import PdfParser
from .table_grid import TableGrid, tariff_pages
from .tariffs import NormalizationResult, normalize_tariffs


@dataclass(frozen=True)
class ParsedDocument:
    source: str
    pages: tuple[DocumentPage, ...]
    tariffs: NormalizationResult

    @property
    def table_grids(self) -> dict[int, dict[int, TableGrid]]:
        """Return logical grids keyed by PDF page number and zero-based table index."""
        return {record.page.number: grids for record, grids in tariff_pages(self.pages)}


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
