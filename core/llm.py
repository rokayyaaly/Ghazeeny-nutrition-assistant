"""Thin wrapper around the Gemini API, shared by all agents.

Setup:
    pip install google-genai
    set the GEMINI_API_KEY environment variable (or put it in a .env file)

Any agent can take an `llm` argument; in tests pass a fake object with the
same `generate_json` / `generate_text` methods so no network is needed.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


class LLMError(RuntimeError):
    """Raised when the model call fails or returns unusable output."""


def _load_dotenv() -> None:
    """Load KEY=VALUE lines from a .env file in the project root, if present."""
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating ```json fences or
    extra text around the object."""
    if not text or not text.strip():
        raise LLMError("Empty response from model")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise LLMError(f"No JSON object in response: {text[:200]!r}")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as e:
            raise LLMError(f"Invalid JSON from model: {e}") from e
    if not isinstance(data, dict):
        raise LLMError("Expected a JSON object at the top level")
    return data


class GeminiLLM:
    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None,
                 temperature: float = 0.0, max_retries: int = 2):
        _load_dotenv()
        try:
            from google import genai  # imported lazily so tests run without the SDK
            from google.genai import types
        except ImportError as e:
            raise LLMError("google-genai is not installed: pip install google-genai") from e

        api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise LLMError("No API key: set GEMINI_API_KEY in your environment or .env file")

        self._client = genai.Client(api_key=api_key)
        self._types = types
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.last_usage: dict[str, int] = {}  # token counts for the evaluation screen

    def _call(self, prompt: str, system: str | None, json_mode: bool) -> str:
        config = self._types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            response_mime_type="application/json" if json_mode else "text/plain",
        )
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.models.generate_content(
                    model=self.model, contents=prompt, config=config)
                usage = getattr(resp, "usage_metadata", None)
                if usage is not None:
                    self.last_usage = {
                        "input_tokens": getattr(usage, "prompt_token_count", 0) or 0,
                        "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
                    }
                return resp.text or ""
            except Exception as e:  # network errors, rate limits, etc.
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"Gemini call failed: {last_err}") from last_err

    def generate_text(self, prompt: str, system: str | None = None) -> str:
        return self._call(prompt, system, json_mode=False)

    def generate_json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        return parse_json(self._call(prompt, system, json_mode=True))
