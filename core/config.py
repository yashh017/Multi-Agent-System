"""Application settings loaded from environment variables or UI overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

DEFAULT_XAI_BASE_URL = "https://api.x.ai/v1"

AVAILABLE_MODELS: list[str] = [
    "grok-4.3",
    "grok-4.5",
    "grok-4.6",
    "grok-4.7",
]

# Groq (console.groq.com) is a different company from xAI's Grok; keys start with "gsk_".
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# Both support tool calling and strict JSON schema output, which this app needs.
GROQ_MODELS: list[str] = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]


def is_groq_key(api_key: str | None) -> bool:
    """Return True if the key was issued by Groq rather than xAI."""
    return bool(api_key) and api_key.strip().startswith("gsk_")


def _clean_env_value(raw: str | None) -> str | None:
    """Return a trimmed env value, or None if blank or still an example placeholder."""
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.lower().startswith("your_"):
        return None
    return cleaned


@dataclass(slots=True)
class Settings:
    """Runtime settings for the multi-agent system powered by xAI Grok."""

    api_key: str | None = None
    base_url: str = DEFAULT_XAI_BASE_URL
    model: str = "grok-4.3"
    max_tool_rounds: int = 6
    router_temperature: float = 0.0
    specialist_temperature: float = 0.2
    facts_agent_api_url: str | None = None
    facts_agent_api_key: str | None = None
    facts_agent_auth_header: str = "Authorization"
    facts_agent_auth_prefix: str = "Bearer"
    facts_agent_timeout: float = 130.0
    code_review_agent_api_url: str | None = None
    code_review_agent_api_key: str | None = None
    code_review_agent_auth_header: str = "X-API-Key"
    code_review_agent_auth_prefix: str = ""
    code_review_agent_provider: str | None = None
    code_review_agent_provider_key: str | None = None
    code_review_agent_repo_id: str | None = None
    code_review_agent_mode: str = "qa"
    code_review_agent_timeout: float = 130.0

    @property
    def has_remote_facts_agent(self) -> bool:
        """Return True when both a remote endpoint URL and API key are configured."""
        return bool(self.facts_agent_api_url and self.facts_agent_api_key)

    @property
    def has_remote_code_review_agent(self) -> bool:
        """Return True when both a remote Code Review endpoint URL and API key are configured."""
        return bool(self.code_review_agent_api_url and self.code_review_agent_api_key)

    @classmethod
    def from_env(
        cls,
        api_key_override: str | None = None,
        model_override: str | None = None,
        base_url_override: str | None = None,
    ) -> "Settings":
        """Build settings from environment variables with optional overrides."""
        resolved_key = (
            api_key_override.strip()
            if api_key_override and api_key_override.strip()
            else os.getenv("XAI_API_KEY", "").strip() or None
        )
        resolved_base_url = (
            base_url_override.strip()
            if base_url_override and base_url_override.strip()
            else os.getenv("XAI_BASE_URL", DEFAULT_XAI_BASE_URL).strip()
            or DEFAULT_XAI_BASE_URL
        )
        resolved_model = (
            model_override.strip()
            if model_override and model_override.strip()
            else os.getenv("GROK_MODEL", "grok-4.3").strip() or "grok-4.3"
        )
        # A Groq key cannot authenticate against xAI (and Groq has no Grok models),
        # so replace xAI defaults with their Groq equivalents.
        if is_groq_key(resolved_key):
            if "api.x.ai" in resolved_base_url:
                resolved_base_url = GROQ_BASE_URL
            if resolved_model.startswith("grok"):
                resolved_model = GROQ_MODELS[0]

        try:
            max_rounds = int(os.getenv("MAX_TOOL_ROUNDS", "6"))
        except ValueError:
            max_rounds = 6

        facts_agent_api_url = _clean_env_value(os.getenv("FACTS_AGENT_API_URL"))
        facts_agent_api_key = _clean_env_value(os.getenv("FACTS_AGENT_API_KEY"))
        facts_agent_auth_header = (
            os.getenv("FACTS_AGENT_AUTH_HEADER", "Authorization").strip()
            or "Authorization"
        )
        facts_agent_auth_prefix = os.getenv("FACTS_AGENT_AUTH_PREFIX", "Bearer").strip()
        try:
            facts_agent_timeout = float(os.getenv("FACTS_AGENT_TIMEOUT", "130"))
        except ValueError:
            facts_agent_timeout = 130.0

        code_review_agent_api_url = _clean_env_value(
            os.getenv("CODE_REVIEW_AGENT_API_URL")
        )
        code_review_agent_api_key = _clean_env_value(
            os.getenv("CODE_REVIEW_AGENT_API_KEY")
        )
        code_review_agent_auth_header = (
            os.getenv("CODE_REVIEW_AGENT_AUTH_HEADER", "X-API-Key").strip()
            or "X-API-Key"
        )
        code_review_agent_auth_prefix = os.getenv(
            "CODE_REVIEW_AGENT_AUTH_PREFIX", ""
        ).strip()
        code_review_agent_provider = _clean_env_value(
            os.getenv("CODE_REVIEW_AGENT_PROVIDER")
        )
        code_review_agent_provider_key = _clean_env_value(
            os.getenv("CODE_REVIEW_AGENT_PROVIDER_KEY")
        )
        code_review_agent_repo_id = _clean_env_value(
            os.getenv("CODE_REVIEW_AGENT_REPO_ID")
        )
        code_review_agent_mode = (
            os.getenv("CODE_REVIEW_AGENT_MODE", "qa").strip() or "qa"
        )
        try:
            code_review_agent_timeout = float(
                os.getenv("CODE_REVIEW_AGENT_TIMEOUT", "130")
            )
        except ValueError:
            code_review_agent_timeout = 130.0

        return cls(
            api_key=resolved_key,
            base_url=resolved_base_url,
            model=resolved_model,
            max_tool_rounds=max(1, min(max_rounds, 12)),
            facts_agent_api_url=facts_agent_api_url,
            facts_agent_api_key=facts_agent_api_key,
            facts_agent_auth_header=facts_agent_auth_header,
            facts_agent_auth_prefix=facts_agent_auth_prefix,
            facts_agent_timeout=max(1.0, min(facts_agent_timeout, 300.0)),
            code_review_agent_api_url=code_review_agent_api_url,
            code_review_agent_api_key=code_review_agent_api_key,
            code_review_agent_auth_header=code_review_agent_auth_header,
            code_review_agent_auth_prefix=code_review_agent_auth_prefix,
            code_review_agent_provider=code_review_agent_provider,
            code_review_agent_provider_key=code_review_agent_provider_key,
            code_review_agent_repo_id=code_review_agent_repo_id,
            code_review_agent_mode=code_review_agent_mode,
            code_review_agent_timeout=max(1.0, min(code_review_agent_timeout, 300.0)),
        )
