"""Ollama LLM client — replaceable model-provider interface."""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"
DEFAULT_TIMEOUT = 120
DEFAULT_MAX_TOKENS = 4096


class OllamaError(Exception):
    """Raised when Ollama API returns an error or is unreachable."""


class OllamaClient:
    """
    Thin wrapper around the Ollama REST API.

    Supports:
    - Single-turn text generation (generate endpoint)
    - Chat-style generation (chat endpoint)
    - Model health check
    - Swappable base URL and model for testing
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = DEFAULT_TIMEOUT,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
        self.timeout = int(os.getenv("OLLAMA_TIMEOUT", timeout))
        self.max_tokens = int(os.getenv("OLLAMA_MAX_TOKENS", max_tokens))

    def is_available(self) -> bool:
        """Return True if the Ollama server is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> list[str]:
        """Return names of models available on this Ollama instance."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
            resp.raise_for_status()
            data = resp.json()
            return [m["name"] for m in data.get("models", [])]
        except requests.RequestException as exc:
            raise OllamaError(f"Cannot list models: {exc}") from exc

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Call the /api/generate endpoint and return the full response text.

        temperature=0.0 for deterministic extraction.
        """
        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens if max_tokens is not None else self.max_tokens,
            },
        }
        if system:
            payload["system"] = system

        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.Timeout:
            raise OllamaError(f"Request timed out after {self.timeout}s")
        except requests.RequestException as exc:
            raise OllamaError(f"Ollama request failed: {exc}") from exc

        try:
            data = resp.json()
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Invalid JSON response from Ollama: {exc}") from exc

        return data.get("response", "")

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Call the /api/chat endpoint with a list of messages.

        Each message: {"role": "system"|"user"|"assistant", "content": "..."}
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens if max_tokens is not None else self.max_tokens,
            },
        }

        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.Timeout:
            raise OllamaError(f"Request timed out after {self.timeout}s")
        except requests.RequestException as exc:
            raise OllamaError(f"Ollama chat request failed: {exc}") from exc

        try:
            data = resp.json()
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Invalid JSON response from Ollama: {exc}") from exc

        return data.get("message", {}).get("content", "")
