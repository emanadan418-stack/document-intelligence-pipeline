"""Unit tests for extraction module — Stage 2."""
from __future__ import annotations

import json
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

from src.extraction.models import (
    ContractExtraction,
    ExtractedField,
    ExtractionResult,
)
from src.extraction.prompts import build_extraction_prompt, build_retry_prompt
from src.extraction.extractor import ContractExtractor
from src.extraction.ollama_client import OllamaClient, OllamaError


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_field(value: Optional[str] = None, evidence: Optional[str] = None, page: int = 1) -> dict:
    return {"value": value, "evidence": evidence, "page_number": page}


FULL_EXTRACTION_JSON = {
    "contract_title": make_field("Software Services Agreement", "This Software Services Agreement", 1),
    "effective_date": make_field("January 15, 2024", "entered into as of January 15, 2024", 1),
    "expiration_date": make_field("December 31, 2025", "continue until December 31, 2025", 1),
    "parties": make_field("Acme Corp and Beta Industries LLC", "between Acme Corp...and Beta Industries LLC", 1),
    "governing_law": make_field("Delaware", "governed by...the laws of the State of Delaware", 1),
    "renewal_terms": make_field("Automatic one-year renewal", "automatically renew for successive one-year terms", 1),
    "notice_period": make_field("60 days", "upon sixty (60) days' prior written notice", 1),
    "payment_terms": make_field("30 days from invoice", "within thirty (30) days of receipt of invoice", 1),
    "liability_limitations": make_field("12 months of fees paid", "not exceed the amounts paid...in the twelve months", 1),
    "confidentiality_obligations": make_field("Mutual confidentiality", "maintain the confidentiality of the other party's", 1),
}

NULL_EXTRACTION_JSON = {
    field: make_field(None, None, None)
    for field in [
        "contract_title", "effective_date", "expiration_date", "parties",
        "governing_law", "renewal_terms", "notice_period", "payment_terms",
        "liability_limitations", "confidentiality_obligations",
    ]
}


def make_parsed_doc(text: str = "Sample contract text", file_path: str = "/tmp/test.pdf"):
    """Create a minimal mock ParsedDocument."""
    from src.parsers.base import DocumentPage, ParsedDocument
    page = DocumentPage(page_number=1, text=text)
    return ParsedDocument(
        file_path=file_path,
        total_pages=1,
        pages=[page],
        parser_name="pymupdf",
    )


# ---------------------------------------------------------------------------
# ExtractedField model tests
# ---------------------------------------------------------------------------

class TestExtractedField:
    def test_valid_field(self):
        f = ExtractedField(value="Delaware", evidence="governed by Delaware law", page_number=2)
        assert f.value == "Delaware"
        assert f.page_number == 2

    def test_null_value(self):
        f = ExtractedField(value=None)
        assert f.value is None

    def test_empty_string_becomes_none(self):
        f = ExtractedField(value="")
        assert f.value is None

    def test_null_string_becomes_none(self):
        f = ExtractedField(value="null")
        assert f.value is None

    def test_na_string_becomes_none(self):
        f = ExtractedField(value="N/A")
        assert f.value is None

    def test_confidence_range(self):
        f = ExtractedField(value="x", confidence=0.9)
        assert f.confidence == 0.9

    def test_invalid_confidence_raises(self):
        with pytest.raises(Exception):
            ExtractedField(value="x", confidence=1.5)

    def test_invalid_page_number_raises(self):
        with pytest.raises(Exception):
            ExtractedField(value="x", page_number=0)


# ---------------------------------------------------------------------------
# ContractExtraction model tests
# ---------------------------------------------------------------------------

class TestContractExtraction:
    def test_full_extraction_valid(self):
        ce = ContractExtraction.model_validate(FULL_EXTRACTION_JSON)
        assert ce.contract_title.value == "Software Services Agreement"
        assert ce.governing_law.value == "Delaware"

    def test_null_extraction_valid(self):
        ce = ContractExtraction.model_validate(NULL_EXTRACTION_JSON)
        assert ce.contract_title.value is None
        assert len(ce.null_fields()) == 10

    def test_missing_fields_use_defaults(self):
        """Missing keys should default to empty ExtractedField, not raise."""
        ce = ContractExtraction.model_validate({})
        assert ce.contract_title.value is None

    def test_to_summary_dict(self):
        ce = ContractExtraction.model_validate(FULL_EXTRACTION_JSON)
        summary = ce.to_summary_dict()
        assert summary["governing_law"] == "Delaware"
        assert len(summary) == 10

    def test_null_fields_list(self):
        data = dict(FULL_EXTRACTION_JSON)
        data["governing_law"] = make_field(None)
        ce = ContractExtraction.model_validate(data)
        assert "governing_law" in ce.null_fields()

    def test_populated_fields_list(self):
        ce = ContractExtraction.model_validate(FULL_EXTRACTION_JSON)
        assert "contract_title" in ce.populated_fields()

    def test_evidence_preserved(self):
        ce = ContractExtraction.model_validate(FULL_EXTRACTION_JSON)
        assert "Delaware" in ce.governing_law.evidence

    def test_invalid_extra_key_ignored(self):
        """Extra keys should not cause failure (Pydantic ignores them by default)."""
        data = dict(FULL_EXTRACTION_JSON)
        data["unexpected_field"] = {"value": "oops"}
        # Should not raise
        ce = ContractExtraction.model_validate(data)
        assert ce.contract_title.value is not None


# ---------------------------------------------------------------------------
# Prompt builder tests
# ---------------------------------------------------------------------------

class TestPrompts:
    def test_extraction_prompt_contains_document(self):
        prompt = build_extraction_prompt("some contract text here")
        assert "some contract text here" in prompt

    def test_extraction_prompt_contains_field_names(self):
        prompt = build_extraction_prompt("text")
        assert "governing_law" in prompt
        assert "effective_date" in prompt

    def test_long_document_truncated(self):
        long_text = "x" * 20000
        prompt = build_extraction_prompt(long_text, max_chars=5000)
        assert "truncated" in prompt.lower()

    def test_retry_prompt_contains_errors(self):
        prompt = build_retry_prompt("doc text", ["Field 'value' is required"])
        assert "value" in prompt.lower()


# ---------------------------------------------------------------------------
# OllamaClient tests (mocked HTTP)
# ---------------------------------------------------------------------------

class TestOllamaClient:
    def test_generate_calls_endpoint(self):
        client = OllamaClient(base_url="http://localhost:11434", model="test-model")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": '{"contract_title": {"value": "Test"}}'}
        mock_response.raise_for_status = MagicMock()

        with patch("requests.post", return_value=mock_response) as mock_post:
            result = client.generate("test prompt")
            assert mock_post.called
            assert "contract_title" in result

    def test_generate_raises_on_connection_error(self):
        import requests as req
        client = OllamaClient(base_url="http://localhost:11434")
        with patch("requests.post", side_effect=req.ConnectionError("refused")):
            with pytest.raises(OllamaError):
                client.generate("prompt")

    def test_is_available_true(self):
        client = OllamaClient()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        with patch("requests.get", return_value=mock_resp):
            assert client.is_available() is True

    def test_is_available_false_on_error(self):
        import requests as req
        client = OllamaClient()
        with patch("requests.get", side_effect=req.ConnectionError):
            assert client.is_available() is False

    def test_chat_returns_content(self):
        client = OllamaClient()
        mock_response = MagicMock()
        mock_response.json.return_value = {"message": {"content": "hello"}}
        mock_response.raise_for_status = MagicMock()
        with patch("requests.post", return_value=mock_response):
            result = client.chat([{"role": "user", "content": "hi"}])
            assert result == "hello"


# ---------------------------------------------------------------------------
# ContractExtractor tests (mocked LLM responses)
# ---------------------------------------------------------------------------

class TestContractExtractor:
    def _make_extractor(self, llm_response: str) -> ContractExtractor:
        """Create an extractor whose client always returns llm_response."""
        client = MagicMock(spec=OllamaClient)
        client.model = "test-model"
        client.generate.return_value = llm_response
        return ContractExtractor(client=client)

    def test_successful_extraction(self):
        extractor = self._make_extractor(json.dumps(FULL_EXTRACTION_JSON))
        doc = make_parsed_doc("Contract with effective date January 15 2024")
        result = extractor.extract(doc)
        assert result.success
        assert result.extraction is not None
        assert result.extraction.contract_title.value == "Software Services Agreement"

    def test_null_values_returned_when_field_absent(self):
        extractor = self._make_extractor(json.dumps(NULL_EXTRACTION_JSON))
        doc = make_parsed_doc("No fields in here")
        result = extractor.extract(doc)
        assert result.success
        assert result.extraction.governing_law.value is None

    def test_empty_document_fails(self):
        client = MagicMock(spec=OllamaClient)
        client.model = "test-model"
        extractor = ContractExtractor(client=client)
        doc = make_parsed_doc(text="   ")  # whitespace only
        result = extractor.extract(doc)
        assert not result.success
        assert "empty" in result.validation_errors[0].lower()
        client.generate.assert_not_called()

    def test_invalid_json_response_sets_error(self):
        extractor = self._make_extractor("This is not JSON at all")
        doc = make_parsed_doc("some text")
        result = extractor.extract(doc)
        assert not result.success
        assert result.validation_errors

    def test_ollama_error_propagates(self):
        client = MagicMock(spec=OllamaClient)
        client.model = "test-model"
        client.generate.side_effect = OllamaError("connection refused")
        extractor = ContractExtractor(client=client)
        doc = make_parsed_doc("text")
        result = extractor.extract(doc)
        assert not result.success
        assert "LLM call failed" in result.validation_errors[0]

    def test_json_inside_markdown_code_block(self):
        """LLM wraps JSON in ```json ... ``` — extractor must strip it."""
        response = "```json\n" + json.dumps(FULL_EXTRACTION_JSON) + "\n```"
        extractor = self._make_extractor(response)
        doc = make_parsed_doc("text")
        result = extractor.extract(doc)
        assert result.success

    def test_latency_recorded(self):
        extractor = self._make_extractor(json.dumps(FULL_EXTRACTION_JSON))
        doc = make_parsed_doc("text")
        result = extractor.extract(doc)
        assert result.latency_seconds is not None
        assert result.latency_seconds >= 0

    def test_hallucinated_value_not_fabricated_on_null(self):
        """
        When the document has no governing law, the extraction should return null,
        not a fabricated jurisdiction.
        """
        response = json.dumps(NULL_EXTRACTION_JSON)
        extractor = self._make_extractor(response)
        doc = make_parsed_doc("Simple NDA with no governing law clause.")
        result = extractor.extract(doc)
        assert result.success
        assert result.extraction.governing_law.value is None

    def test_extraction_result_is_valid(self):
        extractor = self._make_extractor(json.dumps(FULL_EXTRACTION_JSON))
        result = extractor.extract(make_parsed_doc("text"))
        assert result.is_valid

    def test_extraction_result_invalid_with_errors(self):
        extractor = self._make_extractor("bad json")
        result = extractor.extract(make_parsed_doc("text"))
        assert not result.is_valid

    def test_extract_json_strips_leading_text(self):
        """LLM sometimes adds preamble before JSON."""
        preamble = "Here is the extracted JSON:\n" + json.dumps(FULL_EXTRACTION_JSON)
        extractor = self._make_extractor(preamble)
        result = extractor.extract(make_parsed_doc("text"))
        assert result.success
