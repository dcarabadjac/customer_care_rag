"""Entry points used to compose the Customer Care RAG pipeline."""

import sys
from pathlib import Path

# When running from a checkout, use the adjacent parser source. Installed
# deployments can resolve document_parser through the normal import path.
_parser_source = Path(__file__).resolve().parent / "parser-core"
if (_parser_source / "document_parser" / "__init__.py").is_file():
    sys.path.insert(0, str(_parser_source))

from document_parser import DocumentParser, ParsedDocument, PdfParser, parse_document
from document_parser.jsonl import read_parsed_documents
from document_parser.moldindconbank import MoldindconbankProfile


__all__ = ["parse_source", "read_parsed_documents"]


def parse_source(path: str | Path, *, source: str | None = None) -> ParsedDocument:
    """Read one source PDF using the extraction profile for this RAG project."""
    parser = DocumentParser([PdfParser(MoldindconbankProfile())])
    return parse_document(path, parser=parser, source=source)
