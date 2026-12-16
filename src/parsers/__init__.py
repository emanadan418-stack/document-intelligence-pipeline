"""Parser package — PDF ingestion and text extraction."""
from .base import BaseParser, DocumentPage, ParsedDocument
from .pymupdf_parser import PyMuPDFParser
from .ocr_parser import OCRParser, OCR_AVAILABLE
from .utils import normalize_text, clean_whitespace

__all__ = [
    "BaseParser",
    "DocumentPage",
    "ParsedDocument",
    "PyMuPDFParser",
    "OCRParser",
    "OCR_AVAILABLE",
    "normalize_text",
    "clean_whitespace",
]
