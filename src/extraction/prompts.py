"""Prompt templates for contract information extraction."""
from __future__ import annotations

SYSTEM_PROMPT = """You are a contract analysis assistant. Your task is to extract specific information from contract documents.

RULES:
1. Extract ONLY information explicitly stated in the document text provided.
2. If a field is not present, set both "value" and "evidence" to null.
3. NEVER invent, infer, or hallucinate values not supported by the text.
4. For "evidence", copy the exact verbatim sentence or clause from the document.
5. For "page_number", use the number from the [Page N] markers in the text.
6. Return ONLY valid JSON — no markdown, no code blocks, no extra commentary.
"""

EXTRACTION_PROMPT_TEMPLATE = """Extract the following contract information from the document below.

Return a JSON object with exactly these top-level keys, each containing a sub-object with "value", "evidence", and "page_number":

{{
  "contract_title": {{"value": "...", "evidence": "...", "page_number": N}},
  "effective_date": {{"value": "...", "evidence": "...", "page_number": N}},
  "expiration_date": {{"value": "...", "evidence": "...", "page_number": N}},
  "parties": {{"value": "...", "evidence": "...", "page_number": N}},
  "governing_law": {{"value": "...", "evidence": "...", "page_number": N}},
  "renewal_terms": {{"value": "...", "evidence": "...", "page_number": N}},
  "notice_period": {{"value": "...", "evidence": "...", "page_number": N}},
  "payment_terms": {{"value": "...", "evidence": "...", "page_number": N}},
  "liability_limitations": {{"value": "...", "evidence": "...", "page_number": N}},
  "confidentiality_obligations": {{"value": "...", "evidence": "...", "page_number": N}}
}}

Use null (not the string "null") when a field is not found. Do not guess. Do not add extra keys.

DOCUMENT TEXT:
{document_text}
"""

RETRY_PROMPT_TEMPLATE = """Your previous JSON response had validation errors:
{errors}

Please re-read the document text and return corrected JSON.
Ensure all required keys are present and values are either strings or null.
Do not add any keys not in the schema.

DOCUMENT TEXT:
{document_text}
"""


def build_extraction_prompt(document_text: str, max_chars: int = 12000) -> str:
    """Build the extraction prompt, truncating very long documents."""
    truncated = document_text[:max_chars]
    if len(document_text) > max_chars:
        truncated += f"\n\n[Document truncated at {max_chars} characters]"
    return EXTRACTION_PROMPT_TEMPLATE.format(document_text=truncated)


def build_retry_prompt(document_text: str, errors: list[str], max_chars: int = 12000) -> str:
    """Build a retry prompt with validation errors."""
    truncated = document_text[:max_chars]
    error_text = "\n".join(f"- {e}" for e in errors)
    return RETRY_PROMPT_TEMPLATE.format(document_text=truncated, errors=error_text)
