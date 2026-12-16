"""OCR-based PDF parser using Tesseract (optional)."""
from __future__ import annotations

import logging
from pathlib import Path

from .base import BaseParser, DocumentPage, ParsedDocument
from .utils import normalize_text

logger = logging.getLogger(__name__)

# Detect optional OCR dependencies
try:
    import pytesseract  # type: ignore
    from PIL import Image  # type: ignore

    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    logger.debug("pytesseract / Pillow not installed; OCR extraction unavailable.")


class OCRParser(BaseParser):
    """
    Extract text from scanned PDFs using Tesseract OCR.

    Requires: pytesseract, Pillow, and a system Tesseract installation.
    Falls back gracefully when unavailable.
    """

    def __init__(self, dpi: int = 200, lang: str = "eng") -> None:
        self.dpi = dpi
        self.lang = lang

    @property
    def name(self) -> str:
        return "ocr"

    def parse(self, file_path: str | Path) -> ParsedDocument:
        """Parse a PDF using OCR for each page rendered as an image."""
        if not OCR_AVAILABLE:
            return ParsedDocument(
                file_path=str(file_path),
                total_pages=0,
                parser_name=self.name,
                errors=["OCR unavailable: install pytesseract and Pillow"],
                success=False,
            )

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
            return ParsedDocument(
                file_path=str(path),
                total_pages=0,
                parser_name=self.name,
                errors=[f"Cannot open PDF: {exc}"],
                success=False,
            )

        pages: list[DocumentPage] = []
        errors: list[str] = []
        mat = fitz.Matrix(self.dpi / 72, self.dpi / 72)

        for page_index in range(len(doc)):
            try:
                page = doc[page_index]
                pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
                img_bytes = pix.tobytes("png")
                from io import BytesIO

                img = Image.open(BytesIO(img_bytes))
                raw_text = pytesseract.image_to_string(img, lang=self.lang)
                text = normalize_text(raw_text)
                pages.append(DocumentPage(page_number=page_index + 1, text=text))
            except Exception as exc:
                logger.warning("OCR error on page %d: %s", page_index + 1, exc)
                errors.append(f"Page {page_index + 1}: {exc}")
                pages.append(DocumentPage(page_number=page_index + 1, text=""))

        doc.close()

        return ParsedDocument(
            file_path=str(path),
            total_pages=len(pages),
            pages=pages,
            metadata={"parser": "ocr", "dpi": self.dpi, "lang": self.lang},
            parser_name=self.name,
            errors=errors,
            success=True,
        )
