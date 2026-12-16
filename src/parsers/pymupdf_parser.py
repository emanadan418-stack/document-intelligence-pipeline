"""PyMuPDF-based PDF text parser."""
from __future__ import annotations

import logging
from pathlib import Path

from .base import BaseParser, DocumentPage, ParsedDocument
from .utils import normalize_text

logger = logging.getLogger(__name__)


class PyMuPDFParser(BaseParser):
    """Extract text from PDFs using PyMuPDF (fitz)."""

    @property
    def name(self) -> str:
        return "pymupdf"

    def parse(self, file_path: str | Path) -> ParsedDocument:
        """
        Parse a PDF and return a ParsedDocument.

        Handles:
        - Text-based PDFs (native text extraction)
        - Scanned / image-only PDFs (returns empty text, flags in metadata)
        - Corrupted or unreadable PDFs (success=False)
        """
        import pymupdf as fitz  # PyMuPDF >= 2.x

        path = Path(file_path)
        valid, msg = self.validate_file(path)
        if not valid:
            return ParsedDocument(
                file_path=str(path),
                total_pages=0,
                parser_name=self.name,
                errors=[msg],
                success=False,
            )

        try:
            doc = fitz.open(str(path))
        except Exception as exc:
            logger.warning("Failed to open %s: %s", path, exc)
            return ParsedDocument(
                file_path=str(path),
                total_pages=0,
                parser_name=self.name,
                errors=[f"Cannot open PDF: {exc}"],
                success=False,
            )

        pages: list[DocumentPage] = []
        errors: list[str] = []
        is_scanned = True  # assume scanned until text found

        try:
            for page_index in range(len(doc)):
                try:
                    page = doc[page_index]
                    raw_text = page.get_text("text")
                    text = normalize_text(raw_text)
                    if text:
                        is_scanned = False
                    pages.append(DocumentPage(page_number=page_index + 1, text=text))
                except Exception as exc:
                    logger.warning(
                        "Error extracting page %d from %s: %s",
                        page_index + 1,
                        path,
                        exc,
                    )
                    errors.append(f"Page {page_index + 1}: {exc}")
                    pages.append(DocumentPage(page_number=page_index + 1, text=""))

            metadata = {}
            try:
                raw_meta = doc.metadata or {}
                metadata = {k: v for k, v in raw_meta.items() if v}
                metadata["is_scanned"] = is_scanned
                metadata["page_count"] = len(doc)
            except Exception:
                pass

            doc.close()

        except Exception as exc:
            logger.error("Unexpected error parsing %s: %s", path, exc)
            return ParsedDocument(
                file_path=str(path),
                total_pages=0,
                parser_name=self.name,
                errors=[f"Parsing failed: {exc}"],
                success=False,
            )

        return ParsedDocument(
            file_path=str(path),
            total_pages=len(pages),
            pages=pages,
            metadata=metadata,
            parser_name=self.name,
            errors=errors,
            success=True,
        )
