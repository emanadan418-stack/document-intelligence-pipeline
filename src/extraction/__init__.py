"""Extraction package — AI-based structured field extraction."""
from .models import ContractExtraction, ExtractedField, ExtractionResult
from .extractor import ContractExtractor
from .ollama_client import OllamaClient

__all__ = [
    "ContractExtraction",
    "ExtractedField",
    "ExtractionResult",
    "ContractExtractor",
    "OllamaClient",
]
