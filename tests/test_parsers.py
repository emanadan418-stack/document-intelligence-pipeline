"""Unit tests for document parsers — Stage 1."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.parsers import PyMuPDFParser, OCR_AVAILABLE
from src.parsers.base import DocumentPage, ParsedDocument
from src.parsers.utils import normalize_text, clean_whitespace, extract_page_context


# ---------------------------------------------------------------------------
# Utility function tests
# ---------------------------------------------------------------------------

class TestNormalizeText:
    def test_removes_extra_spaces(self):
        assert normalize_text("hello   world") == "hello world"

    def test_collapses_triple_newlines(self):
        result = normalize_text("a\n\n\n\nb")
        assert "\n\n\n" not in result

    def test_replaces_ligatures(self):
        assert "fi" in normalize_text("ﬁle")  # ﬁ -> fi

    def test_replaces_smart_quotes(self):
        result = normalize_text("“hello”")
        assert '"' in result

    def test_empty_string(self):
        assert normalize_text("") == ""

    def test_unicode_normalization(self):
        # Composed vs decomposed forms should normalize to same
        import unicodedata
        s = unicodedata.normalize("NFD", "café")
        assert normalize_text(s)  # should not raise


class TestCleanWhitespace:
    def test_strips_leading_trailing(self):
        assert clean_whitespace("  hello  ") == "hello"

    def test_collapses_tabs(self):
        assert clean_whitespace("hello\t\tworld") == "hello world"


class TestExtractPageContext:
    def test_finds_keyword_on_page(self):
        from src.parsers.base import DocumentPage
        pages = [DocumentPage(page_number=1, text="The effective date is January 1 2024.")]
        results = extract_page_context(pages, "effective date")
        assert len(results) == 1
        assert results[0]["page_number"] == 1
        assert "effective date" in results[0]["snippet"].lower()

    def test_no_match_returns_empty(self):
        from src.parsers.base import DocumentPage
        pages = [DocumentPage(page_number=1, text="Some unrelated text.")]
        results = extract_page_context(pages, "governing law")
        assert results == []

    def test_multiple_pages(self):
        from src.parsers.base import DocumentPage
        pages = [
            DocumentPage(page_number=1, text="parties agree to governing law"),
            DocumentPage(page_number=2, text="governing law is Delaware"),
        ]
        results = extract_page_context(pages, "governing law")
        assert len(results) == 2
        assert {r["page_number"] for r in results} == {1, 2}


# ---------------------------------------------------------------------------
# PyMuPDF parser tests
# ---------------------------------------------------------------------------

class TestPyMuPDFParser:
    @pytest.fixture(autouse=True)
    def parser(self):
        self.parser = PyMuPDFParser()

    def test_parser_name(self):
        assert self.parser.name == "pymupdf"

    def test_parse_valid_pdf(self, sample_pdf):
        result = self.parser.parse(sample_pdf)
        assert result.success
        assert result.total_pages >= 1
        assert isinstance(result.pages[0], DocumentPage)
        assert result.parser_name == "pymupdf"

    def test_parse_extracts_text(self, sample_pdf):
        result = self.parser.parse(sample_pdf)
        full = result.full_text.lower()
        # Sample contract should contain these keywords
        assert "agreement" in full or "services" in full

    def test_parse_multi_page(self, multi_page_pdf):
        result = self.parser.parse(multi_page_pdf)
        assert result.success
        assert result.total_pages == 3
        assert result.pages[0].page_number == 1
        assert result.pages[2].page_number == 3

    def test_page_text_on_multi_page(self, multi_page_pdf):
        result = self.parser.parse(multi_page_pdf)
        for page in result.pages:
            assert f"Page {page.page_number}" in page.text or page.text == ""

    def test_empty_pdf_no_text(self, empty_pdf):
        result = self.parser.parse(empty_pdf)
        assert result.success
        assert result.total_pages >= 1
        # Blank pages should have empty or whitespace text
        for page in result.pages:
            assert page.text.strip() == ""

    def test_corrupted_pdf_fails_gracefully(self, corrupted_pdf):
        result = self.parser.parse(corrupted_pdf)
        assert not result.success
        assert len(result.errors) > 0

    def test_zero_byte_file_fails(self, zero_byte_file):
        result = self.parser.parse(zero_byte_file)
        assert not result.success

    def test_non_pdf_extension_fails(self, non_pdf_file):
        result = self.parser.parse(non_pdf_file)
        assert not result.success

    def test_missing_file_fails(self, tmp_path):
        result = self.parser.parse(tmp_path / "does_not_exist.pdf")
        assert not result.success
        assert "not found" in result.errors[0].lower()

    def test_metadata_extracted(self, sample_pdf):
        result = self.parser.parse(sample_pdf)
        assert isinstance(result.metadata, dict)
        assert "page_count" in result.metadata

    def test_full_text_includes_page_markers(self, multi_page_pdf):
        result = self.parser.parse(multi_page_pdf)
        full = result.full_text
        assert "[Page 1]" in full
        assert "[Page 2]" in full

    def test_total_chars_and_words(self, sample_pdf):
        result = self.parser.parse(sample_pdf)
        assert result.total_chars > 0
        assert result.total_words > 0

    def test_get_page_by_number(self, multi_page_pdf):
        result = self.parser.parse(multi_page_pdf)
        page = result.get_page(2)
        assert page is not None
        assert page.page_number == 2

    def test_get_page_nonexistent_returns_none(self, multi_page_pdf):
        result = self.parser.parse(multi_page_pdf)
        assert result.get_page(99) is None


# ---------------------------------------------------------------------------
# OCR parser tests (skipped if pytesseract unavailable)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not OCR_AVAILABLE, reason="pytesseract not installed")
class TestOCRParser:
    def test_parser_name(self):
        from src.parsers import OCRParser
        assert OCRParser().name == "ocr"

    def test_ocr_on_text_pdf(self, sample_pdf):
        from src.parsers import OCRParser
        parser = OCRParser(dpi=150)
        result = parser.parse(sample_pdf)
        assert result.success
        assert result.total_pages >= 1

    def test_ocr_corrupted_pdf_fails(self, corrupted_pdf):
        from src.parsers import OCRParser
        result = OCRParser().parse(corrupted_pdf)
        assert not result.success


class TestOCRParserUnavailable:
    """When OCR is not available, the parser should fail gracefully."""

    def test_unavailable_returns_error(self, sample_pdf, monkeypatch):
        """Simulate OCR unavailable."""
        import src.parsers.ocr_parser as ocr_mod
        original = ocr_mod.OCR_AVAILABLE
        monkeypatch.setattr(ocr_mod, "OCR_AVAILABLE", False)
        from src.parsers.ocr_parser import OCRParser
        result = OCRParser().parse(sample_pdf)
        assert not result.success
        assert "unavailable" in result.errors[0].lower()
        monkeypatch.setattr(ocr_mod, "OCR_AVAILABLE", original)
