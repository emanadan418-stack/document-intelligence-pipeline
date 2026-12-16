"""Shared test fixtures."""
from __future__ import annotations

import io
from pathlib import Path

import pytest


SAMPLE_CONTRACT_TEXT = """
SOFTWARE SERVICES AGREEMENT

This Software Services Agreement ("Agreement") is entered into as of January 15, 2024
("Effective Date") between Acme Corp, a Delaware corporation ("Service Provider"),
and Beta Industries LLC, a California limited liability company ("Client").

1. SERVICES
Service Provider agrees to provide software development services as described in
Schedule A attached hereto.

2. TERM
This Agreement shall commence on the Effective Date and continue until December 31, 2025
("Expiration Date"), unless earlier terminated.

3. PAYMENT TERMS
Client shall pay Service Provider the fees set forth in Schedule B within thirty (30) days
of receipt of invoice.

4. GOVERNING LAW
This Agreement shall be governed by and construed in accordance with the laws of the
State of Delaware.

5. NOTICE PERIOD
Either party may terminate this Agreement upon sixty (60) days' prior written notice.

6. RENEWAL
This Agreement shall automatically renew for successive one-year terms unless either
party provides written notice of non-renewal at least ninety (90) days prior to the
end of the then-current term.

7. LIMITATION OF LIABILITY
IN NO EVENT SHALL EITHER PARTY BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES. THE MAXIMUM LIABILITY OF EITHER PARTY SHALL NOT
EXCEED THE AMOUNTS PAID BY CLIENT IN THE TWELVE MONTHS PRECEDING THE CLAIM.

8. CONFIDENTIALITY
Each party agrees to maintain the confidentiality of the other party's Confidential
Information and not to disclose such information to any third party without prior
written consent.

IN WITNESS WHEREOF, the parties have executed this Agreement as of the date first written above.

ACME CORP                           BETA INDUSTRIES LLC
By: John Smith                      By: Jane Doe
Title: CEO                          Title: President
"""


def make_pdf_bytes(text: str = SAMPLE_CONTRACT_TEXT) -> bytes:
    """Create a minimal multi-page PDF from plain text using PyMuPDF."""
    import pymupdf as fitz

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4
    # Insert text in blocks of ~3000 chars per page
    chunk_size = 3000
    chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    for i, chunk in enumerate(chunks):
        if i == 0:
            page = doc[0]
        else:
            page = doc.new_page(width=595, height=842)
        page.insert_text(
            (50, 50),
            chunk,
            fontsize=10,
            fontname="helv",
        )

    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """A valid, text-based PDF with sample contract content."""
    pdf_path = tmp_path / "sample_contract.pdf"
    pdf_path.write_bytes(make_pdf_bytes())
    return pdf_path


@pytest.fixture
def empty_pdf(tmp_path: Path) -> Path:
    """A valid but empty PDF (blank pages, no text)."""
    import pymupdf as fitz

    doc = fitz.open()
    doc.new_page()
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(buf.getvalue())
    return pdf_path


@pytest.fixture
def corrupted_pdf(tmp_path: Path) -> Path:
    """A file with .pdf extension but invalid/corrupted content."""
    pdf_path = tmp_path / "corrupted.pdf"
    pdf_path.write_bytes(b"This is not a valid PDF file content")
    return pdf_path


@pytest.fixture
def zero_byte_file(tmp_path: Path) -> Path:
    """A zero-byte file with .pdf extension."""
    pdf_path = tmp_path / "zero.pdf"
    pdf_path.write_bytes(b"")
    return pdf_path


@pytest.fixture
def non_pdf_file(tmp_path: Path) -> Path:
    """A plain text file (wrong extension)."""
    txt_path = tmp_path / "document.txt"
    txt_path.write_text("This is a text file, not a PDF.")
    return txt_path


@pytest.fixture
def multi_page_pdf(tmp_path: Path) -> Path:
    """A PDF with explicit content on multiple pages."""
    import pymupdf as fitz

    doc = fitz.open()
    for i in range(3):
        page = doc.new_page(width=595, height=842)
        page.insert_text(
            (50, 50),
            f"Page {i + 1} content. This is test contract page {i + 1}.",
            fontsize=12,
        )
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    pdf_path = tmp_path / "multi_page.pdf"
    pdf_path.write_bytes(buf.getvalue())
    return pdf_path
