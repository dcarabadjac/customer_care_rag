"""Entry points used to compose the Customer Care RAG pipeline."""

from pathlib import Path

from parser_core import DocumentParser, ParsedDocument, PdfParser, parse_document
from parser_core.jsonl import read_parsed_documents
from parser_core.moldindconbank import MoldindconbankProfile


__all__ = ["parse_source", "read_parsed_documents"]


def parse_source(path: str | Path, *, source: str | None = None) -> ParsedDocument:
    """Read one source PDF using the extraction profile for this RAG project."""
    parser = DocumentParser([PdfParser(MoldindconbankProfile())])
    return parse_document(path, parser=parser, source=source)
