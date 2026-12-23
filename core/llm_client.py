"""Wrapper around the OpenAI-compatible xAI Grok API client."""

from __future__ import annotations

from typing import Any
from core.config import Settings


class GrokClientError(RuntimeError):
    """Raised when the xAI Grok client cannot be initialized or called."""


def create_grok_client(settings: Settings) -> Any:
    """Create a configured OpenAI client pointing at the xAI Grok API.

    Raises:
        GrokClientError: If no API key is configured or ``openai`` is missing.
    """
    if not settings.api_key:
        raise GrokClientError(
            "XAI_API_KEY is not set. Add it to your .env file, environment "
            "variables, or the Streamlit sidebar to run live Grok agents."
        )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise GrokClientError(
            "The 'openai' package is not installed. Run: pip install openai"
        ) from exc

    return OpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        # Avoid Brotli decompression bug between httpx2 and older brotlicffi builds (e.g. Anaconda 1.1.0.0).
        default_headers={"Accept-Encoding": "gzip, deflate"},
    )
