"""HTTP/SSE adapter for an external (remote) Code Review specialist agent."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from core.registry import SPECIALIST_METADATA
from core.schemas import AgentId, AgentResponse, RoutingDecision, ToolCallRecord

_ANSWER_KEYS = ("answer", "response", "review", "output", "content", "message", "text", "result")


class RemoteCodeReviewError(RuntimeError):
    """Raised when calling the remote Code Review agent fails."""


def _normalize_endpoint_url(raw_url: str) -> str:
    """Ensure scheme is present and append /v1/agent/ask when only a host root is given."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise RemoteCodeReviewError("CODE_REVIEW_AGENT_API_URL is empty.")
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"
    if cleaned.rstrip("/").count("/") == 2:
        cleaned = f"{cleaned.rstrip('/')}/v1/agent/ask"
    return cleaned


def _format_findings(findings: Any) -> str:
    """Format structured findings from the Code Review API into compact markdown."""
    if not isinstance(findings, list) or not findings:
        return ""

    lines: list[str] = ["**Structured Findings**"]
    for item in findings[:20]:
        if not isinstance(item, dict):
            continue
        severity = str(item.get("severity") or "INFO").upper()
        title = str(
            item.get("title")
            or item.get("rule")
            or item.get("message")
            or item.get("description")
            or "Finding"
        ).strip()
        file_path = str(item.get("file") or item.get("path") or "").strip()
        line_no = item.get("line") or item.get("line_number")
        location = f"`{file_path}:{line_no}`" if file_path and line_no else (
            f"`{file_path}`" if file_path else (f"Line {line_no}" if line_no else "")
        )
        prefix = f"- **[{severity}]**"
        loc_part = f" {location}" if location else ""
        lines.append(f"{prefix}{loc_part} — {title}")
    return "\n".join(lines) if len(lines) > 1 else ""


def _parse_sse_stream(raw_text: str) -> tuple[str, dict[str, Any], list[str]]:
    """Parse Server-Sent Events (`step`, `token`, `result`, `error`) from /v1/agent/ask."""
    steps: list[str] = []
    tokens: list[str] = []
    result_payload: dict[str, Any] = {}
    error_message = ""

    normalized = raw_text.replace("\r\n", "\n")
    for block in normalized.split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if not data_lines:
            continue
        raw_data = "\n".join(data_lines)
        try:
            data = json.loads(raw_data)
        except json.JSONDecodeError:
            if event_name == "token":
                tokens.append(raw_data)
            continue

        if not isinstance(data, dict):
            continue
        if event_name == "step":
            step_name = str(data.get("name") or data.get("step") or "").strip()
            if step_name:
                steps.append(step_name)
        elif event_name == "token":
            text = data.get("text")
            if isinstance(text, str):
                tokens.append(text)
        elif event_name == "result":
            result_payload = data
        elif event_name == "error":
            error_message = str(
                data.get("detail") or data.get("error") or data.get("message") or data
            )

    if error_message and not result_payload:
        raise RemoteCodeReviewError(f"Remote Code Review agent stream error: {error_message}")

    answer = ""
    if isinstance(result_payload.get("answer"), str):
        answer = result_payload["answer"].strip()
    if not answer and tokens:
        answer = "".join(tokens).strip()
    return answer, result_payload, steps


def _extract_json_answer(payload: Any) -> str:
    """Extract answer text from standard JSON responses."""
    if isinstance(payload, str):
        return payload.strip()
    if isinstance(payload, dict):
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    return msg["content"].strip()
        for key in _ANSWER_KEYS:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


class RemoteCodeReviewAgent:
    """Delegates Code Review queries to an external Code Review Team API (SSE or JSON)."""

    agent_id = AgentId.CODE_REVIEW

    def __init__(
        self,
        api_url: str,
        api_key: str,
        *,
        timeout: float = 130.0,
        auth_header: str = "X-API-Key",
        auth_prefix: str = "",
        provider: str | None = None,
        provider_key: str | None = None,
        repo_id: str | None = None,
        mode: str = "qa",
    ) -> None:
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise RemoteCodeReviewError("CODE_REVIEW_AGENT_API_KEY is empty.")

        self.api_url = _normalize_endpoint_url(api_url)
        self.api_key = cleaned_key
        self.timeout = timeout
        self.auth_header = auth_header.strip() or "X-API-Key"
        self.auth_prefix = auth_prefix.strip()
        self.provider = (provider or "").strip() or None
        self.provider_key = (provider_key or "").strip() or None
        self.repo_id = (repo_id or "").strip() or None
        self.mode = mode.strip() or "qa"
        self.meta = SPECIALIST_METADATA[self.agent_id]

    def _build_headers(self) -> dict[str, str]:
        auth_value = (
            f"{self.auth_prefix} {self.api_key}"
            if self.auth_prefix
            else self.api_key
        )
        headers = {
            self.auth_header: auth_value,
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "Accept-Encoding": "identity",
        }
        if self.provider and self.provider_key:
            headers["X-Provider"] = self.provider
            headers["X-Provider-Key"] = self.provider_key
        return headers

    def run(
        self,
        query: str,
        routing: RoutingDecision | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AgentResponse:
        """POST the code review request and parse either an SSE stream or JSON payload."""
        started = time.perf_counter()
        body: dict[str, Any] = {
            "query": query,
            "mode": self.mode,
        }
        if self.repo_id:
            body["repo_id"] = self.repo_id

        request = urllib.request.Request(
            self.api_url,
            data=json.dumps(body).encode("utf-8"),
            headers=self._build_headers(),
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                content_type = (resp.headers.get("Content-Type") or "").lower()
                raw_text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
            snippet = err_body[:400] if err_body else exc.reason
            raise RemoteCodeReviewError(
                f"Remote Code Review agent returned HTTP {exc.code}: {snippet}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RemoteCodeReviewError(
                f"Could not reach remote Code Review agent at {self.api_url}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise RemoteCodeReviewError(
                f"Remote Code Review agent timed out after {self.timeout:.0f}s."
            ) from exc

        steps: list[str] = []
        payload: dict[str, Any] = {}
        is_sse = (
            "text/event-stream" in content_type
            or raw_text.lstrip().startswith(("event:", "data:"))
        )
        if is_sse:
            answer, payload, steps = _parse_sse_stream(raw_text)
        else:
            try:
                decoded = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise RemoteCodeReviewError(
                    f"Remote Code Review agent returned non-JSON response: {raw_text[:200]}"
                ) from exc
            if isinstance(decoded, dict):
                payload = decoded
            answer = _extract_json_answer(decoded)

        if not answer:
            raise RemoteCodeReviewError(
                "Remote Code Review agent response did not include an answer."
            )

        findings_md = _format_findings(payload.get("findings"))
        if findings_md:
            answer = f"{answer}\n\n{findings_md}"

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        tool_calls = [
            ToolCallRecord(
                tool_name="remote_code_review_api",
                arguments={"mode": self.mode, "repo_id": self.repo_id or ""},
                result={
                    "steps": steps,
                    "finding_count": len(payload.get("findings", []))
                    if isinstance(payload.get("findings"), list)
                    else 0,
                },
                duration_ms=elapsed_ms,
            )
        ]
        model = str(payload.get("model") or "remote-code-review")
        return AgentResponse(
            agent_id=self.agent_id,
            agent_name=f"{self.meta.name} (Remote)",
            answer=answer,
            tool_calls=tool_calls,
            model=model,
            latency_ms=elapsed_ms,
        )
