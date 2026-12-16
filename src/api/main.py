"""FastAPI backend for the Document Intelligence Pipeline."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ..extraction.extractor import ContractExtractor
from ..extraction.models import ExtractionResult
from ..parsers.pymupdf_parser import PyMuPDFParser

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Document Intelligence Pipeline",
    description="Extract structured contract information from PDFs using local LLMs.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_parser = PyMuPDFParser()
_extractor: Optional[ContractExtractor] = None


def get_extractor() -> ContractExtractor:
    global _extractor
    if _extractor is None:
        _extractor = ContractExtractor()
    return _extractor


MAX_UPLOAD_MB = 100


class HealthResponse(BaseModel):
    status: str
    ollama_available: bool
    model: str


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Check service health and Ollama availability."""
    extractor = get_extractor()
    available = extractor.client.is_available()
    return HealthResponse(
        status="ok",
        ollama_available=available,
        model=extractor.client.model,
    )


@app.post("/extract")
async def extract_contract(file: UploadFile = File(...)) -> JSONResponse:
    """
    Upload a PDF contract and return structured extraction results.

    - Validates file type and size.
    - Parses text with PyMuPDF.
    - Extracts contract fields with the configured Ollama model.
    - Returns validated JSON with evidence and page references.
    """
    # Validate file type
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, detail="Only PDF files are accepted.")

    contents = await file.read()

    # Validate size
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(
            413, detail=f"File exceeds maximum size of {MAX_UPLOAD_MB} MB."
        )
    if len(contents) == 0:
        raise HTTPException(400, detail="Uploaded file is empty.")

    # Save to temp file for parsing
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name

    try:
        # Parse
        parsed = _parser.parse(tmp_path)
        if not parsed.success:
            raise HTTPException(
                422,
                detail=f"PDF parsing failed: {'; '.join(parsed.errors)}",
            )

        # Extract
        extractor = get_extractor()
        result: ExtractionResult = extractor.extract(parsed)

        # Build response
        response_data = {
            "file_name": file.filename,
            "total_pages": parsed.total_pages,
            "total_words": parsed.total_words,
            "parser_used": parsed.parser_name,
            "model_used": result.model_used,
            "success": result.success,
            "latency_seconds": result.latency_seconds,
            "validation_errors": result.validation_errors,
            "extraction": None,
        }

        if result.extraction:
            response_data["extraction"] = result.extraction.model_dump()
            response_data["summary"] = result.extraction.to_summary_dict()
            response_data["populated_fields"] = result.extraction.populated_fields()
            response_data["null_fields"] = result.extraction.null_fields()

        return JSONResponse(content=response_data)

    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@app.get("/models")
def list_models() -> JSONResponse:
    """List available Ollama models."""
    extractor = get_extractor()
    try:
        models = extractor.client.list_models()
        return JSONResponse({"models": models, "current": extractor.client.model})
    except Exception as exc:
        return JSONResponse({"models": [], "error": str(exc)}, status_code=503)
