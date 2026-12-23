"""Base specialist agent implementing an explicit, traceable Grok (xAI) tool-calling loop."""

from __future__ import annotations

import inspect
import json
import re
import time
import typing
from typing import Any, Callable

from core.config import Settings
from core.registry import SPECIALIST_METADATA
from core.schemas import AgentId, AgentResponse, RoutingDecision, ToolCallRecord

_PYTHON_TO_JSON_TYPE: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _parse_google_docstring(docstring: str | None) -> tuple[str, dict[str, str]]:
    """Extract summary description and per-argument descriptions from a Google-style docstring."""
    if not docstring:
        return "", {}

    lines = inspect.cleandoc(docstring).splitlines()
    summary_lines: list[str] = []
    arg_docs: dict[str, str] = {}
    in_args = False
    current_arg: str | None = None

    for line in lines:
        stripped = line.strip()
        if stripped == "Args:":
            in_args = True
            current_arg = None
            continue
        if in_args and re.match(r"^(Returns|Raises|Yields|Note|Example|Examples):$", stripped):
            in_args = False
            current_arg = None
            continue

        if not in_args:
            if stripped and not arg_docs:
                summary_lines.append(stripped)
            continue

        match = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\([^)]*\))?:\s*(.+)$", stripped)
        if match:
            current_arg = match.group(1)
            arg_docs[current_arg] = match.group(2).strip()
        elif current_arg and stripped:
            arg_docs[current_arg] += " " + stripped

    return " ".join(summary_lines).strip(), arg_docs


def _resolve_json_type(annotation: Any) -> str:
    """Map a Python type annotation to a JSON Schema primitive type."""
    origin = typing.get_origin(annotation)
    if origin in (list, tuple, set):
        return "array"
    if origin is dict:
        return "object"
    if origin is typing.Union:
        non_none = [a for a in typing.get_args(annotation) if a is not type(None)]
        if non_none:
            return _resolve_json_type(non_none[0])
    return _PYTHON_TO_JSON_TYPE.get(annotation, "string")


def callable_to_openai_tool(fn: Callable[..., Any]) -> dict[str, Any]:
    """Convert a typed Python callable into an OpenAI/xAI function tool definition."""
    summary, arg_docs = _parse_google_docstring(inspect.getdoc(fn))
    sig = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        if name == "self":
            continue
        annotation = hints.get(name, param.annotation)
        json_type = _resolve_json_type(annotation)
        prop: dict[str, Any] = {"type": json_type}
        if name in arg_docs:
            prop["description"] = arg_docs[name]
        if json_type == "array":
            prop["items"] = {"type": "string"}
        properties[name] = prop
        if param.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": summary or f"Execute {fn.__name__}.",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _serialize_tool_calls(tool_calls: list[Any]) -> list[dict[str, Any]]:
    """Serialize SDK or stub tool call objects into plain Chat Completions dicts."""
    serialized: list[dict[str, Any]] = []
    for call in tool_calls:
        fn = getattr(call, "function", None)
        serialized.append(
            {
                "id": getattr(call, "id", ""),
                "type": "function",
                "function": {
                    "name": getattr(fn, "name", ""),
                    "arguments": getattr(fn, "arguments", "{}"),
                },
            }
        )
    return serialized


def _parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any], str | None]:
    """Parse JSON-encoded function-call arguments safely."""
    if isinstance(raw_args, dict):
        return raw_args, None
    if raw_args is None or raw_args == "":
        return {}, None
    try:
        parsed = json.loads(str(raw_args))
    except json.JSONDecodeError as exc:
        return {}, f"Invalid JSON arguments: {exc}"
    if not isinstance(parsed, dict):
        return {}, f"Expected JSON object arguments, got {type(parsed).__name__}."
    return parsed, None


class BaseSpecialistAgent:
    """Shared execution engine for all four xAI Grok-powered specialist agents."""

    agent_id: AgentId
    system_instruction: str

    def __init__(
        self,
        client: Any,
        settings: Settings,
        tools: list[Callable[..., Any]],
    ) -> None:
        self.client = client
        self.settings = settings
        self.tools = tools
        self._tool_map: dict[str, Callable[..., Any]] = {
            fn.__name__: fn for fn in tools
        }
        self._tool_schemas: list[dict[str, Any]] = [
            callable_to_openai_tool(fn) for fn in tools
        ]
        self.meta = SPECIALIST_METADATA[self.agent_id]

    def _build_initial_prompt(
        self,
        query: str,
        routing: RoutingDecision | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        sections: list[str] = []
        if history:
            recent = history[-6:]
            formatted = "\n".join(
                f"{msg.get('role', 'user').capitalize()}: {msg.get('content', '')[:500]}"
                for msg in recent
            )
            sections.append(f"Recent conversation context:\n{formatted}")
        if routing is not None:
            entities = ", ".join(routing.key_entities) if routing.key_entities else "None"
            sections.append(
                f"Router analysis:\n- Intent: {routing.extracted_intent}\n- Entities: {entities}"
            )
        sections.append(f"User query:\n{query}")
        return "\n\n".join(sections)

    def _execute_tool(self, name: str, args: dict[str, Any]) -> ToolCallRecord:
        started = time.perf_counter()
        fn = self._tool_map.get(name)
        if fn is None:
            return ToolCallRecord(
                tool_name=name,
                arguments=args,
                error=f"Unknown tool '{name}'.",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        try:
            result = fn(**args)
            return ToolCallRecord(
                tool_name=name,
                arguments=args,
                result=result,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception as exc:
            return ToolCallRecord(
                tool_name=name,
                arguments=args,
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )

    def run(
        self,
        query: str,
        routing: RoutingDecision | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AgentResponse:
        """Execute the specialist agent with explicit function-calling trace capture."""
        started = time.perf_counter()
        tool_records: list[ToolCallRecord] = []

        prompt = self._build_initial_prompt(query, routing=routing, history=history)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_instruction},
            {"role": "user", "content": prompt},
        ]

        final_answer = ""
        for _ in range(self.settings.max_tool_rounds):
            request_kwargs: dict[str, Any] = {
                "model": self.settings.model,
                "messages": messages,
                "temperature": self.settings.specialist_temperature,
            }
            if self._tool_schemas:
                request_kwargs["tools"] = self._tool_schemas
                request_kwargs["tool_choice"] = "auto"

            response = self.client.chat.completions.create(**request_kwargs)
            assistant_msg = response.choices[0].message
            tool_calls = getattr(assistant_msg, "tool_calls", None) or []

            if not tool_calls:
                final_answer = (getattr(assistant_msg, "content", None) or "").strip()
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": getattr(assistant_msg, "content", None) or "",
                    "tool_calls": _serialize_tool_calls(tool_calls),
                }
            )

            for call in tool_calls:
                fn = getattr(call, "function", None)
                call_name = getattr(fn, "name", "")
                raw_args = getattr(fn, "arguments", "{}")
                parsed_args, parse_error = _parse_tool_arguments(raw_args)

                if parse_error is not None:
                    record = ToolCallRecord(
                        tool_name=call_name,
                        arguments={},
                        error=parse_error,
                        duration_ms=0.0,
                    )
                else:
                    record = self._execute_tool(call_name, parsed_args)

                tool_records.append(record)
                payload = (
                    {"result": record.result}
                    if record.error is None
                    else {"error": record.error}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": getattr(call, "id", ""),
                        "content": json.dumps(payload, default=str),
                    }
                )

        if not final_answer:
            # Final synthesis turn without tools if the tool loop hit its cap.
            messages.append(
                {
                    "role": "user",
                    "content": "Using all tool results above, provide your complete final answer now.",
                }
            )
            fallback_resp = self.client.chat.completions.create(
                model=self.settings.model,
                messages=messages,
                temperature=self.settings.specialist_temperature,
            )
            final_answer = (
                getattr(fallback_resp.choices[0].message, "content", None) or ""
            ).strip() or (
                "I gathered tool data for your request, but could not synthesize a final response."
            )

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return AgentResponse(
            agent_id=self.agent_id,
            agent_name=self.meta.name,
            answer=final_answer,
            tool_calls=tool_records,
            model=self.settings.model,
            latency_ms=elapsed_ms,
        )
