"""Contract field extractor — orchestrates parsing, LLM call, and validation."""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Optional

from pydantic import ValidationError

from .models import ContractExtraction, ExtractionResult
from .ollama_client import OllamaClient, OllamaError
from .prompts import SYSTEM_PROMPT, build_extraction_prompt, build_retry_prompt

logger = logging.getLogger(__name__)

MAX_RETRIES = 2


class ContractExtractor:
    """
    Orchestrates the full extraction pipeline:
    document text → LLM prompt → JSON → Pydantic validation → ExtractionResult.
    """

    def __init__(self, client: Optional[OllamaClient] = None) -> None:
        self.client = client or OllamaClient()

    def extract(self, parsed_doc) -> ExtractionResult:
        """
        Run extraction on a ParsedDocument.

        Returns ExtractionResult with validated ContractExtraction or errors.
        """
        file_path = parsed_doc.file_path
        document_text = parsed_doc.full_text

        # Check if there is actual content beyond page markers
        actual_text = " ".join(p.text for p in parsed_doc.pages).strip()
        if not actual_text:
            return ExtractionResult(
                file_path=file_path,
                parser_used=parsed_doc.parser_name,
                model_used=self.client.model,
                success=False,
                validation_errors=["Document text is empty — cannot extract fields."],
            )

        start_time = time.monotonic()
        prompt = build_extraction_prompt(document_text)
        raw_response = ""
        validation_errors: list[str] = []
        extraction: Optional[ContractExtraction] = None
        retry_count = 0

        for attempt in range(MAX_RETRIES + 1):
            try:
                raw_response = self.client.generate(
                    prompt=prompt,
                    system=SYSTEM_PROMPT,
                    temperature=0.0,
                )
            except OllamaError as exc:
                return ExtractionResult(
                    file_path=file_path,
                    parser_used=parsed_doc.parser_name,
                    model_used=self.client.model,
                    raw_response=str(exc),
                    success=False,
                    validation_errors=[f"LLM call failed: {exc}"],
                    retry_count=attempt,
                    latency_seconds=time.monotonic() - start_time,
                )

            json_text, parse_error = self._extract_json(raw_response)
            if parse_error:
                validation_errors = [parse_error]
                if attempt < MAX_RETRIES:
                    prompt = build_retry_prompt(document_text, validation_errors)
                    retry_count = attempt + 1
                    continue
                else:
                    break

            try:
                extraction = ContractExtraction.model_validate(json_text)
                validation_errors = []
                break
            except ValidationError as exc:
                validation_errors = [str(e) for e in exc.errors()]
                if attempt < MAX_RETRIES:
                    prompt = build_retry_prompt(document_text, validation_errors)
                    retry_count = attempt + 1
                else:
                    extraction = None

        latency = time.monotonic() - start_time

        return ExtractionResult(
            file_path=file_path,
            parser_used=parsed_doc.parser_name,
            model_used=self.client.model,
            extraction=extraction,
            raw_response=raw_response,
            validation_errors=validation_errors,
            success=extraction is not None,
            retry_count=retry_count,
            latency_seconds=latency,
        )

    @staticmethod
    def _extract_json(text: str) -> tuple[dict, Optional[str]]:
        """
        Extract the first JSON object from an LLM response string.

        Returns (parsed_dict, None) on success, ({}, error_message) on failure.
        """
        # Strip markdown code blocks if present
        text = re.sub(r"```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = text.replace("```", "")

        # Find the first { ... } block
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start == -1 or brace_end == -1:
            return {}, "No JSON object found in LLM response"

        json_str = text[brace_start : brace_end + 1]
        try:
            return json.loads(json_str), None
        except json.JSONDecodeError as exc:
            return {}, f"JSON parse error: {exc}"
