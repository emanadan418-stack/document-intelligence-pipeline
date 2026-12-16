"""Text normalisation utilities for parsed document content."""
from __future__ import annotations

import re
import unicodedata


def clean_whitespace(text: str) -> str:
    """Collapse multiple whitespace characters into a single space and strip."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_text(text: str) -> str:
    """
    Normalise Unicode, remove control characters, and clean whitespace.

    Preserves newlines so paragraph structure is kept.
    """
    # Normalise Unicode to NFC
    text = unicodedata.normalize("NFC", text)
    # Replace common ligatures
    replacements = {
        "ﬁ": "fi",
        "ﬂ": "fl",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "--",
        " ": " ",  # non-breaking space
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # Remove control chars except newline/tab
    text = "".join(
        ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t"
    )
    return clean_whitespace(text)


def extract_page_context(
    pages: list,  # list[DocumentPage]
    keyword: str,
    context_chars: int = 300,
) -> list[dict]:
    """
    Search all pages for a keyword and return surrounding context snippets.

    Returns a list of dicts with keys: page_number, snippet, start, end.
    """
    results = []
    keyword_lower = keyword.lower()
    for page in pages:
        text = page.text
        idx = 0
        while True:
            pos = text.lower().find(keyword_lower, idx)
            if pos == -1:
                break
            start = max(0, pos - context_chars // 2)
            end = min(len(text), pos + len(keyword) + context_chars // 2)
            results.append(
                {
                    "page_number": page.page_number,
                    "snippet": text[start:end],
                    "start": start,
                    "end": end,
                }
            )
            idx = pos + 1
    return results
