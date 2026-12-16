"""Abstract base classes for document parsers."""
from __future__ import annotations

import abc
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class DocumentPage:
    """Text and metadata for a single document page."""

    page_number: int  # 1-indexed
    text: str
    char_count: int = 0
    word_count: int = 0

    def __post_init__(self) -> None:
        self.char_count = len(self.text)
        self.word_count = len(self.text.split())


@dataclass
class ParsedDocument:
    """Result of parsing a PDF document."""

    file_path: str
    total_pages: int
    pages: list[DocumentPage] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    parser_name: str = ""
    errors: list[str] = field(default_factory=list)
    success: bool = True

    @property
    def full_text(self) -> str:
        """Concatenate all page text with page markers."""
        parts = []
        for page in self.pages:
            parts.append(f"[Page {page.page_number}]\n{page.text}")
        return "\n\n".join(parts)

    @property
    def total_chars(self) -> int:
        return sum(p.char_count for p in self.pages)

    @property
    def total_words(self) -> int:
        return sum(p.word_count for p in self.pages)

    def get_page(self, page_number: int) -> Optional[DocumentPage]:
        """Return a page by 1-based page number."""
        for page in self.pages:
            if page.page_number == page_number:
                return page
        return None


class BaseParser(abc.ABC):
    """Abstract base class for all document parsers."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Human-readable parser name."""

    @abc.abstractmethod
    def parse(self, file_path: str | Path) -> ParsedDocument:
        """
        Parse a PDF file and return a ParsedDocument.

        Must not raise on expected errors — instead set success=False
        and append an error message.
        """

    def validate_file(self, file_path: str | Path) -> tuple[bool, str]:
        """Validate that the file exists and is a readable PDF."""
        path = Path(file_path)
        if not path.exists():
            return False, f"File not found: {file_path}"
        if path.suffix.lower() != ".pdf":
            return False, f"Expected a .pdf file, got: {path.suffix}"
        if path.stat().st_size == 0:
            return False, "File is empty"
        # Rough max size guard — 100 MB
        if path.stat().st_size > 100 * 1024 * 1024:
            return False, "File exceeds maximum size of 100 MB"
        return True, ""
