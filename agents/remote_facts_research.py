"""HTTP adapter for an external (remote) Facts & Research specialist agent."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from core.registry import SPECIALIST_METADATA
from core.schemas import AgentId, AgentResponse, RoutingDecision, ToolCallRecord

_ANSWER_KEYS = ("answer", "response", "output", "content", "message", "text", "result")


def _normalize_mode(mode: str | None) -> str | None:
    """Normalize user-selected Facts & Research mode to 'check' or 'research'."""
    if not mode:
        return None
    cleaned = mode.strip().lower()
    if cleaned in {"check", "fact", "facts", "fact_check", "fact-check", "verify"}:
        return "check"
    if cleaned in {"research", "deep_research", "deep-research"}:
        return "research"
    raise RemoteAgentError(
        f"Unsupported Facts & Research mode {mode!r}. Expected 'check' or 'research'."
    )


def _select_mode(query: str, routing: RoutingDecision | None = None) -> str:
    """Choose 'check' for claim-verification queries, otherwise 'research'."""
    combined = f"{query} {routing.extracted_intent if routing else ''}".lower()
    check_keywords = (
        "verify",
        "fact check",
        "fact-check",
        "factcheck",
        "true or false",
        "claim",
        "check whether",
        "is it true",
    )
    if any(kw in combined for kw in check_keywords):
        return "check"
    return "research"


class RemoteAgentError(RuntimeError):
    """Raised when calling the remote Facts & Research agent fails."""


def _extract_answer(payload: Any) -> str:
    """Extract the assistant answer text from common remote agent JSON shapes."""
    if isinstance(payload, str) and payload.strip():
        return payload.strip()

    if isinstance(payload, dict):
        # OpenAI-compatible chat completion response
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    return msg["content"].strip()
                if isinstance(first.get("text"), str):
                    return first["text"].strip()

        for key in _ANSWER_KEYS:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, dict):
                nested = _extract_answer(value)
                if nested:
                    return nested

        data = payload.get("data")
        if isinstance(data, (dict, str)):
            nested = _extract_answer(data)
            if nested:
                return nested

    return ""


def _format_answer_with_metadata(answer: str, payload: Any) -> str:
    """Append verdict and clickable source citations when the remote API returns them."""
    if not isinstance(payload, dict):
        return answer

    parts: list[str] = []
    verdict = payload.get("verdict")
    if isinstance(verdict, str) and verdict.strip():
        parts.append(f"**Verdict:** `{verdict.strip()}`")

    parts.append(answer)

    sources = payload.get("sources")
    if isinstance(sources, list) and sources:
        source_lines: list[str] = []
        for idx, src in enumerate(sources, start=1):
            if not isinstance(src, dict):
                continue
            num = src.get("number") or idx
            title = str(src.get("title") or src.get("site") or f"Source {num}").strip()
            url = str(src.get("url") or "").strip()
            site = str(src.get("site") or "").strip()
            note = str(src.get("note") or "").strip()
            label = f"[{title}]({url})" if url.startswith(("http://", "https://")) else title
            meta_bits = [bit for bit in (site if site and site.lower() not in title.lower() else "", note) if bit]
            suffix = f" — {', '.join(meta_bits)}" if meta_bits else ""
            source_lines.append(f"- [{num}] {label}{suffix}")
        if source_lines:
            parts.append("**Sources**\n" + "\n".join(source_lines))

    return "\n\n".join(parts)


def _extract_tool_calls(
    payload: Any,
    *,
    mode: str = "research",
    elapsed_ms: float = 0.0,
) -> list[ToolCallRecord]:
    """Map remote tool call traces (or search metadata) into ToolCallRecord items."""
    if not isinstance(payload, dict):
        return []
    raw_calls = payload.get("tool_calls")
    if isinstance(raw_calls, list) and raw_calls:
        records: list[ToolCallRecord] = []
        for item in raw_calls:
            if not isinstance(item, dict):
                continue
            name = str(item.get("tool_name") or item.get("name") or "remote_tool")
            args = item.get("arguments")
            if not isinstance(args, dict):
                args = {}
            try:
                duration_ms = float(item.get("duration_ms") or 0.0)
            except (TypeError, ValueError):
                duration_ms = 0.0
            error_val = item.get("error")
            records.append(
                ToolCallRecord(
                    tool_name=name,
                    arguments=args,
                    result=item.get("result"),
                    error=str(error_val) if error_val else None,
                    duration_ms=duration_ms,
                )
            )
        return records

    # Synthesize a trace entry for APIs returning search/sources/verdict fields directly.
    if any(key in payload for key in ("search", "sources", "verdict")):
        try:
            remote_ms = float(payload.get("ms") or elapsed_ms)
        except (TypeError, ValueError):
            remote_ms = elapsed_ms
        sources = payload.get("sources")
        return [
            ToolCallRecord(
                tool_name="remote_facts_research_api",
                arguments={"mode": mode, "search": payload.get("search", "")},
                result={
                    "verdict": payload.get("verdict"),
                    "source_count": len(sources) if isinstance(sources, list) else 0,
                },
                duration_ms=remote_ms,
            )
        ]
    return []


class RemoteFactsResearchAgent:
    """Delegates Facts & Research queries to an external HTTP agent API."""

    agent_id = AgentId.FACTS_RESEARCH

    def __init__(
        self,
        api_url: str,
        api_key: str,
        *,
        timeout: float = 130.0,
        auth_header: str = "Authorization",
        auth_prefix: str = "Bearer",
    ) -> None:
        cleaned_url = api_url.strip()
        if not cleaned_url.startswith(("http://", "https://")):
            raise RemoteAgentError(
                f"FACTS_AGENT_API_URL must start with http:// or https:// (got {cleaned_url!r})."
            )
        if not api_key.strip():
            raise RemoteAgentError("FACTS_AGENT_API_KEY is empty.")

        self.api_url = cleaned_url
        self.api_key = api_key.strip()
        self.timeout = timeout
        self.auth_header = auth_header.strip() or "Authorization"
        self.auth_prefix = auth_prefix.strip()
        self.meta = SPECIALIST_METADATA[self.agent_id]

    def _build_headers(self) -> dict[str, str]:
        auth_value = (
            f"{self.auth_prefix} {self.api_key}"
            if self.auth_prefix
            else self.api_key
        )
        return {
            self.auth_header: auth_value,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        }

    def run(
        self,
        query: str,
        routing: RoutingDecision | None = None,
        history: list[dict[str, str]] | None = None,
        mode: str | None = None,
    ) -> AgentResponse:
        """POST the routed query to the remote Facts & Research endpoint."""
        started = time.perf_counter()
        resolved_mode = _normalize_mode(mode) or _select_mode(query, routing=routing)
        body = {
            "question": query,
            "mode": resolved_mode,
        }
        request = urllib.request.Request(
            self.api_url,
            data=json.dumps(body).encode("utf-8"),
            headers=self._build_headers(),
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
            snippet = err_body[:400] if err_body else exc.reason
            raise RemoteAgentError(
                f"Remote Facts & Research agent returned HTTP {exc.code}: {snippet}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RemoteAgentError(
                f"Could not reach remote Facts & Research agent at {self.api_url}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise RemoteAgentError(
                f"Remote Facts & Research agent timed out after {self.timeout:.0f}s."
            ) from exc

        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise RemoteAgentError(
                "Remote Facts & Research agent returned non-JSON response: "
                f"{raw_text[:200]}"
            ) from exc

        answer = _extract_answer(payload)
        if not answer:
            raise RemoteAgentError(
                "Remote Facts & Research agent response did not include an answer field. "
                f"Top-level keys: {list(payload.keys()) if isinstance(payload, dict) else type(payload).__name__}"
            )

        model = (
            str(payload.get("model"))
            if isinstance(payload, dict) and payload.get("model")
            else "remote-facts-research"
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        formatted_answer = _format_answer_with_metadata(answer, payload)
        return AgentResponse(
            agent_id=self.agent_id,
            agent_name=f"{self.meta.name} (Remote)",
            answer=formatted_answer,
            tool_calls=_extract_tool_calls(
                payload, mode=resolved_mode, elapsed_ms=elapsed_ms
            ),
            model=model,
            latency_ms=elapsed_ms,
        )
