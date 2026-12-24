"""Orchestration tests verifying Grok routing, schemas, clarification, and tool-call loop."""

from __future__ import annotations

import json
import sys
import types as py_types
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.base import callable_to_openai_tool
from agents.facts_research import FactsResearchAgent
from agents.intermediator import MultiAgentSystem
from agents.remote_code_review import RemoteCodeReviewAgent
from agents.remote_facts_research import RemoteAgentError, RemoteFactsResearchAgent
from core.config import Settings
from core.schemas import AgentId, RoutingDecision
from tools.hospitality_tools import HospitalityToolset


def _make_tool_call(call_id: str, name: str, arguments: Any) -> Any:
    raw_args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return py_types.SimpleNamespace(
        id=call_id,
        type="function",
        function=py_types.SimpleNamespace(name=name, arguments=raw_args),
    )


def _make_completion(
    content: str = "",
    tool_calls: list[Any] | None = None,
) -> Any:
    message = py_types.SimpleNamespace(content=content, tool_calls=tool_calls or [])
    choice = py_types.SimpleNamespace(message=message)
    return py_types.SimpleNamespace(choices=[choice])


class _FakeCompletions:
    def __init__(self, scripted_responses: list[Any]) -> None:
        self._responses = list(scripted_responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        assert self._responses, "Unexpected extra call to chat.completions.create"
        return self._responses.pop(0)


class _FakeClient:
    def __init__(self, scripted_responses: list[Any]) -> None:
        self.chat = py_types.SimpleNamespace(completions=_FakeCompletions(scripted_responses))


def test_callable_to_openai_tool_schema() -> None:
    toolset = HospitalityToolset()
    schema = callable_to_openai_tool(toolset.search_hotels)

    assert schema["type"] == "function"
    fn = schema["function"]
    assert fn["name"] == "search_hotels"
    params = fn["parameters"]
    assert params["additionalProperties"] is False
    assert params["required"] == ["city"]
    assert params["properties"]["city"]["type"] == "string"
    assert params["properties"]["max_price"]["type"] == "number"
    assert params["properties"]["min_rating"]["type"] == "number"
    assert "Destination city" in params["properties"]["city"]["description"]


def test_routes_and_executes_specialist_tool_loop() -> None:
    decision = RoutingDecision(
        selected_agent=AgentId.CODE_REVIEW,
        confidence=0.96,
        rationale="User asked to review a Python function for security issues.",
        extracted_intent="security_code_review",
        key_entities=["Python", "subprocess"],
    )
    tool_call = _make_tool_call(
        "call_1",
        "scan_security_issues",
        {"code": "subprocess.run(cmd, shell=True)"},
    )
    client = _FakeClient(
        [
            _make_completion(content=decision.model_dump_json()),
            _make_completion(tool_calls=[tool_call]),
            _make_completion(
                content="Found HIGH severity command injection risk using shell=True."
            ),
        ]
    )

    system = MultiAgentSystem(settings=Settings(api_key="test-xai-key"), client=client)
    result = system.ask("Review this: subprocess.run(cmd, shell=True)")

    assert result.clarification_only is False
    assert result.routing.selected_agent == AgentId.CODE_REVIEW
    assert result.response is not None
    assert result.response.agent_id == AgentId.CODE_REVIEW
    assert result.response.model == "grok-4.3"
    assert len(result.response.tool_calls) == 1
    assert result.response.tool_calls[0].tool_name == "scan_security_issues"
    assert result.response.tool_calls[0].error is None
    assert result.response.tool_calls[0].result["issue_count"] == 1
    assert "command injection" in result.response.answer.lower()

    # Verify strict JSON schema format was sent to the Intermediator router call.
    router_call = client.chat.completions.calls[0]
    assert router_call["response_format"]["type"] == "json_schema"
    assert router_call["response_format"]["json_schema"]["strict"] is True
    router_schema = router_call["response_format"]["json_schema"]["schema"]
    assert "facts_mode" in router_schema["required"]
    assert router_schema["properties"]["facts_mode"]["enum"] == ["", "check", "research"]

    # Verify tool result message used OpenAI-compatible role="tool" + matching tool_call_id.
    followup_messages = client.chat.completions.calls[2]["messages"]
    tool_msgs = [m for m in followup_messages if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["tool_call_id"] == "call_1"


def test_malformed_tool_json_is_captured_gracefully() -> None:
    decision = RoutingDecision(
        selected_agent=AgentId.FACTS_RESEARCH,
        confidence=0.9,
        rationale="Math calculation query.",
        extracted_intent="calculate",
    )
    bad_call = _make_tool_call("call_bad", "calculate_expression", "{not-valid-json")
    client = _FakeClient(
        [
            _make_completion(content=decision.model_dump_json()),
            _make_completion(tool_calls=[bad_call]),
            _make_completion(content="Recovered after invalid tool JSON."),
        ]
    )

    system = MultiAgentSystem(settings=Settings(api_key="test-xai-key"), client=client)
    result = system.ask("Calculate 2+2")

    assert result.response is not None
    assert result.response.tool_calls[0].error is not None
    assert "Invalid JSON arguments" in result.response.tool_calls[0].error
    assert result.response.answer == "Recovered after invalid tool JSON."


def test_clarification_short_circuits_specialist() -> None:
    decision = RoutingDecision(
        selected_agent=AgentId.FACTS_RESEARCH,
        confidence=0.35,
        rationale="Query is too vague to assign confidently.",
        extracted_intent="ambiguous_help",
        needs_clarification=True,
        clarification_question="Could you clarify whether you need research, travel, code review, or incident help?",
    )
    client = _FakeClient([_make_completion(content=decision.model_dump_json())])

    system = MultiAgentSystem(settings=Settings(api_key="test-xai-key"), client=client)
    result = system.ask("help")

    assert result.clarification_only is True
    assert result.response is None
    assert "clarify" in result.routing.clarification_question.lower()
    assert len(client.chat.completions.calls) == 1


def test_empty_query_returns_clarification_without_api_call() -> None:
    client = _FakeClient([])
    system = MultiAgentSystem(settings=Settings(api_key="test-xai-key"), client=client)
    result = system.ask("   ")

    assert result.clarification_only is True
    assert result.response is None
    assert len(client.chat.completions.calls) == 0


def test_routes_incident_and_creates_ticket() -> None:
    decision = RoutingDecision(
        selected_agent=AgentId.INCIDENT_RESPONSE,
        confidence=0.98,
        rationale="Production outage report affecting users.",
        extracted_intent="triage_outage",
        key_entities=["payments-api", "503"],
    )
    ticket_call = _make_tool_call(
        "call_inc",
        "create_incident_ticket",
        {
            "title": "Payments API 503",
            "severity": "SEV1",
            "service": "payments-api",
            "summary": "DB pool exhausted",
        },
    )
    client = _FakeClient(
        [
            _make_completion(content=decision.model_dump_json()),
            _make_completion(tool_calls=[ticket_call]),
            _make_completion(content="Opened SEV1 ticket INC-1001 for payments-api."),
        ]
    )

    system = MultiAgentSystem(settings=Settings(api_key="test-xai-key"), client=client)
    result = system.ask("payments-api is down with 503 errors, please open a ticket.")

    assert result.response is not None
    assert result.response.agent_id == AgentId.INCIDENT_RESPONSE
    assert system.incident_tools.list_active_incidents("SEV1")["active_count"] == 1
    assert result.response.tool_calls[0].result["incident"]["incident_id"] == "INC-1001"


def test_groq_key_switches_xai_defaults_to_groq() -> None:
    settings = Settings.from_env(
        api_key_override="gsk_test",
        model_override="grok-4.3",
        base_url_override="https://api.x.ai/v1",
    )
    assert settings.base_url == "https://api.groq.com/openai/v1"
    assert settings.model == "openai/gpt-oss-120b"


def test_xai_key_keeps_xai_settings() -> None:
    settings = Settings.from_env(
        api_key_override="xai-test",
        model_override="grok-4.3",
        base_url_override="https://api.x.ai/v1",
    )
    assert settings.base_url == "https://api.x.ai/v1"
    assert settings.model == "grok-4.3"


def test_remote_facts_config_ignores_placeholders(monkeypatch: Any) -> None:
    monkeypatch.setenv("FACTS_AGENT_API_URL", "https://example.com/facts")
    monkeypatch.setenv("FACTS_AGENT_API_KEY", "your_api_key_here")
    settings = Settings.from_env(api_key_override="xai-test")
    assert settings.has_remote_facts_agent is False

    system = MultiAgentSystem(settings=settings, client=_FakeClient([]))
    assert isinstance(system.specialists[AgentId.FACTS_RESEARCH], FactsResearchAgent)


def test_routes_facts_research_to_remote_agent(monkeypatch: Any) -> None:
    import io
    import urllib.request

    captured: dict[str, Any] = {}

    class _FakeHTTPResponse(io.BytesIO):
        def __enter__(self) -> "_FakeHTTPResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    def _fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["timeout"] = timeout
        captured["body"] = json.loads(req.data.decode("utf-8"))
        payload = {
            "answer": "JWST orbits the Sun-Earth L2 point.",
            "model": "friend-facts-v2",
            "tool_calls": [
                {
                    "tool_name": "friend_kb_search",
                    "arguments": {"query": "JWST"},
                    "result": {"hits": 1},
                    "duration_ms": 12.5,
                }
            ],
        }
        return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    decision = RoutingDecision(
        selected_agent=AgentId.FACTS_RESEARCH,
        confidence=0.97,
        rationale="Factual space telescope question.",
        extracted_intent="lookup_jwst_orbit",
        key_entities=["JWST"],
    )
    client = _FakeClient([_make_completion(content=decision.model_dump_json())])
    settings = Settings(
        api_key="test-xai-key",
        facts_agent_api_url="https://friend.example.com/api/facts",
        facts_agent_api_key="secret-friend-key",
    )
    system = MultiAgentSystem(settings=settings, client=client)

    assert isinstance(system.specialists[AgentId.FACTS_RESEARCH], RemoteFactsResearchAgent)
    result = system.ask("Does JWST orbit Earth?")

    assert captured["url"] == "https://friend.example.com/api/facts"
    assert captured["auth"] == "Bearer secret-friend-key"
    assert captured["body"] == {
        "question": "Does JWST orbit Earth?",
        "mode": "research",
    }
    assert result.response is not None
    assert result.response.agent_name == "Facts & Research Agent (Remote)"
    assert result.response.model == "friend-facts-v2"
    assert result.response.answer == "JWST orbits the Sun-Earth L2 point."
    assert len(result.response.tool_calls) == 1
    assert result.response.tool_calls[0].tool_name == "friend_kb_search"
    # Only the router called the primary LLM client; specialist ran remotely.
    assert len(client.chat.completions.calls) == 1


def test_remote_facts_check_mode_and_metadata_formatting(monkeypatch: Any) -> None:
    import io
    import urllib.request

    captured_body: dict[str, Any] = {}

    class _FakeHTTPResponse(io.BytesIO):
        def __enter__(self) -> "_FakeHTTPResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    def _fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        captured_body.update(json.loads(req.data.decode("utf-8")))
        payload = {
            "answer": "JWST orbits the Sun-Earth L2 point, not Earth [1].",
            "model": "gemini-3.5-flash-lite",
            "ms": 4200,
            "search": "Wikipedia",
            "verdict": "False",
            "sources": [
                {
                    "number": 1,
                    "title": "James Webb Space Telescope",
                    "site": "Wikipedia",
                    "url": "https://en.wikipedia.org/wiki/James_Webb_Space_Telescope",
                }
            ],
        }
        return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    agent = RemoteFactsResearchAgent(
        api_url="https://friend.example.com/api/facts",
        api_key="secret-key",
    )
    resp = agent.run("Verify whether JWST orbits the Earth?")
    assert captured_body["mode"] == "check"
    assert "**Verdict:** `False`" in resp.answer
    assert "[James Webb Space Telescope](https://en.wikipedia.org/wiki/James_Webb_Space_Telescope)" in resp.answer
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].tool_name == "remote_facts_research_api"


def test_remote_facts_custom_header_and_openai_shape(monkeypatch: Any) -> None:
    import io
    import urllib.request

    seen_headers: dict[str, str] = {}

    class _FakeHTTPResponse(io.BytesIO):
        def __enter__(self) -> "_FakeHTTPResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    def _fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        seen_headers["x-api-key"] = req.get_header("X-api-key") or ""
        payload = {"choices": [{"message": {"content": "Verified via remote agent."}}]}
        return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    agent = RemoteFactsResearchAgent(
        api_url="https://friend.example.com/v1/chat",
        api_key="raw-key-123",
        auth_header="X-API-Key",
        auth_prefix="",
    )
    resp = agent.run("Verify this claim.")
    assert seen_headers["x-api-key"] == "raw-key-123"
    assert resp.answer == "Verified via remote agent."


def test_remote_facts_http_error_raises_remote_agent_error(monkeypatch: Any) -> None:
    import io
    import urllib.error
    import urllib.request

    def _fake_urlopen(req: Any, timeout: float = 0) -> Any:
        raise urllib.error.HTTPError(
            url=req.full_url,
            code=401,
            msg="Unauthorized",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error": "invalid api key"}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    agent = RemoteFactsResearchAgent(
        api_url="https://friend.example.com/api/facts",
        api_key="bad-key",
    )
    try:
        agent.run("Test query")
    except RemoteAgentError as exc:
        assert "HTTP 401" in str(exc)
        assert "invalid api key" in str(exc)
    else:
        raise AssertionError("Expected RemoteAgentError")


def test_intermediator_auto_selects_facts_mode_for_remote_agent(monkeypatch: Any) -> None:
    import io
    import urllib.request

    sent_payloads: list[dict[str, Any]] = []

    class _FakeHTTPResponse(io.BytesIO):
        def __enter__(self) -> "_FakeHTTPResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    def _fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        sent_payloads.append(body)
        return _FakeHTTPResponse(
            json.dumps({"answer": f"Answered in {body['mode']} mode."}).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    research_decision = RoutingDecision(
        selected_agent=AgentId.FACTS_RESEARCH,
        confidence=0.96,
        rationale="Open-ended evidence synthesis question.",
        extracted_intent="research_homework_effectiveness",
        facts_mode="research",
    )
    check_decision = RoutingDecision(
        selected_agent=AgentId.FACTS_RESEARCH,
        confidence=0.98,
        rationale="Specific claim verification question.",
        extracted_intent="verify_jwst_orbit",
        facts_mode="check",
    )
    client = _FakeClient(
        [
            _make_completion(content=research_decision.model_dump_json()),
            _make_completion(content=check_decision.model_dump_json()),
        ]
    )
    settings = Settings(
        api_key="test-xai-key",
        facts_agent_api_url="https://friend.example.com/api/facts",
        facts_agent_api_key="secret-friend-key",
    )
    system = MultiAgentSystem(settings=settings, client=client)

    res_research = system.ask("Does homework improve school results?")
    assert res_research.facts_mode == "research"
    assert sent_payloads[0] == {
        "question": "Does homework improve school results?",
        "mode": "research",
    }

    res_check = system.ask("Verify whether JWST orbits the Earth.")
    assert res_check.facts_mode == "check"
    assert sent_payloads[1] == {
        "question": "Verify whether JWST orbits the Earth.",
        "mode": "check",
    }


def test_route_then_dispatch_respects_user_facts_mode(monkeypatch: Any) -> None:
    import io
    import urllib.request

    sent_modes: list[str] = []

    class _FakeHTTPResponse(io.BytesIO):
        def __enter__(self) -> "_FakeHTTPResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    def _fake_urlopen(req: Any, timeout: float = 0) -> _FakeHTTPResponse:
        body = json.loads(req.data.decode("utf-8"))
        sent_modes.append(body["mode"])
        return _FakeHTTPResponse(
            json.dumps({"answer": f"Answered in {body['mode']} mode."}).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    decision = RoutingDecision(
        selected_agent=AgentId.FACTS_RESEARCH,
        confidence=0.95,
        rationale="General factual/research question.",
        extracted_intent="explain_quantum_computing",
    )
    client = _FakeClient([_make_completion(content=decision.model_dump_json())])
    settings = Settings(
        api_key="test-xai-key",
        facts_agent_api_url="https://friend.example.com/api/facts",
        facts_agent_api_key="secret-friend-key",
    )
    system = MultiAgentSystem(settings=settings, client=client)

    routed, latency_ms, clarification_only = system.route("Explain quantum computing")
    assert clarification_only is False
    assert routed.selected_agent == AgentId.FACTS_RESEARCH

    # User explicitly picks Fact Check even though query lacks "verify" keyword.
    check_res = system.dispatch(
        "Explain quantum computing",
        decision=routed,
        routing_latency_ms=latency_ms,
        facts_mode="check",
    )
    assert check_res.facts_mode == "check"
    assert sent_modes == ["check"]
    # Router was only invoked once across route + dispatch.
    assert len(client.chat.completions.calls) == 1

    research_res = system.dispatch(
        "Explain quantum computing",
        decision=routed,
        routing_latency_ms=latency_ms,
        facts_mode="research",
    )
    assert research_res.facts_mode == "research"
    assert sent_modes == ["check", "research"]
    assert len(client.chat.completions.calls) == 1


class _FailingSpecialist:
    def __init__(self, msg: str = "Agent offline") -> None:
        self._msg = msg

    def run(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(self._msg)


class _FailingClient:
    def __init__(self, error_msg: str = "Primary LLM down") -> None:
        def _create(**kwargs: Any) -> Any:
            raise RuntimeError(error_msg)

        self.chat = py_types.SimpleNamespace(
            completions=py_types.SimpleNamespace(create=_create)
        )


def test_remote_facts_failure_falls_back_to_local_facts_agent(monkeypatch: Any) -> None:
    import io
    import urllib.error
    import urllib.request

    def _fake_urlopen(req: Any, timeout: float = 0) -> Any:
        raise urllib.error.HTTPError(
            url=req.full_url,
            code=503,
            msg="Service Unavailable",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"down"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    decision = RoutingDecision(
        selected_agent=AgentId.FACTS_RESEARCH,
        confidence=0.95,
        rationale="Claim verification.",
        extracted_intent="verify_jwst",
        facts_mode="check",
    )
    client = _FakeClient(
        [
            _make_completion(content=decision.model_dump_json()),
            _make_completion(content="Answered by local Facts & Research fallback."),
        ]
    )
    settings = Settings(
        api_key="test-xai-key",
        facts_agent_api_url="https://friend.example.com/api/facts",
        facts_agent_api_key="secret-key",
    )
    system = MultiAgentSystem(settings=settings, client=client)

    result = system.ask("Verify whether JWST orbits the Earth.")
    assert result.fallback_used is True
    assert "HTTP 503" in result.fallback_reason
    assert result.facts_mode == "check"
    assert result.response is not None
    assert result.response.agent_name == "Facts & Research Agent (Local Fallback)"
    assert "local Facts & Research fallback" in result.response.answer


def test_any_specialist_failure_falls_back_to_intermediator_direct_llm() -> None:
    for agent_id in AgentId:
        decision = RoutingDecision(
            selected_agent=agent_id,
            confidence=0.94,
            rationale="Matched specialist.",
            extracted_intent="test_intent",
        )
        client = _FakeClient(
            [
                _make_completion(content=decision.model_dump_json()),
                _make_completion(content=f"Backup answer for {agent_id.value}."),
            ]
        )
        system = MultiAgentSystem(settings=Settings(api_key="test-xai-key"), client=client)
        system.specialists[agent_id] = _FailingSpecialist("503 refusing requests")
        if agent_id == AgentId.FACTS_RESEARCH:
            system.intermediator.local_facts_fallback = None
        if agent_id == AgentId.CODE_REVIEW:
            system.intermediator.local_code_review_fallback = None

        result = system.ask(f"Test query for {agent_id.value}")
        assert result.fallback_used is True
        assert "503 refusing requests" in result.fallback_reason
        assert result.response is not None
        assert result.response.agent_name.startswith("Intermediator Fallback (")
        assert result.response.answer == f"Backup answer for {agent_id.value}."


def test_missing_specialist_uses_fallback_instead_of_keyerror() -> None:
    decision = RoutingDecision(
        selected_agent=AgentId.HOSPITALITY,
        confidence=0.92,
        rationale="Hotel search.",
        extracted_intent="find_hotel",
    )
    client = _FakeClient(
        [
            _make_completion(content=decision.model_dump_json()),
            _make_completion(content="Backup hotel suggestions."),
        ]
    )
    system = MultiAgentSystem(settings=Settings(api_key="test-xai-key"), client=client)
    del system.specialists[AgentId.HOSPITALITY]

    result = system.ask("Find a hotel in Tokyo")
    assert result.fallback_used is True
    assert "not registered" in result.fallback_reason
    assert result.response is not None
    assert result.response.answer == "Backup hotel suggestions."


def test_offline_local_tool_fallback_when_specialist_and_llm_both_fail() -> None:
    cases = [
        (AgentId.FACTS_RESEARCH, "James Webb Space Telescope launch", "search_knowledge_base"),
        (AgentId.HOSPITALITY, "Find me a hotel in Tokyo", "search_hotels"),
        (AgentId.CODE_REVIEW, "```python\nsubprocess.run(cmd, shell=True)\n```", "scan_security_issues"),
        (AgentId.INCIDENT_RESPONSE, "payments-api down 503 DBPoolTimeout", "search_runbooks"),
    ]
    for agent_id, query, expected_tool in cases:
        system = MultiAgentSystem(
            settings=Settings(api_key="test-xai-key"),
            client=_FailingClient("Primary LLM unreachable"),
        )
        system.specialists[agent_id] = _FailingSpecialist("Specialist unreachable")
        if agent_id == AgentId.FACTS_RESEARCH:
            system.intermediator.local_facts_fallback = None
        if agent_id == AgentId.CODE_REVIEW:
            system.intermediator.local_code_review_fallback = None

        decision = RoutingDecision(
            selected_agent=agent_id,
            confidence=0.9,
            rationale="Fallback test.",
            extracted_intent="fallback_test",
        )
        result = system.dispatch(query, decision=decision)
        assert result.fallback_used is True
        assert result.response is not None
        assert result.response.agent_name.startswith("Offline Local Fallback (")
        assert result.response.model == "local-fallback"
        assert any(tc.tool_name == expected_tool for tc in result.response.tool_calls)
        assert "local offline tools" in result.response.answer.lower()


def test_remote_code_review_sse_and_headers(monkeypatch: Any) -> None:
    import io
    import urllib.request

    captured: dict[str, Any] = {}

    class _FakeSSEResponse(io.BytesIO):
        headers = {"Content-Type": "text/event-stream"}

        def __enter__(self) -> "_FakeSSEResponse":
            return self

        def __exit__(self, *args: Any) -> None:
            self.close()

    def _fake_urlopen(req: Any, timeout: float = 0) -> _FakeSSEResponse:
        captured["url"] = req.full_url
        captured["api_key"] = req.get_header("X-api-key")
        captured["provider"] = req.get_header("X-provider")
        captured["provider_key"] = req.get_header("X-provider-key")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        sse = (
            'event: step\ndata: {"name": "Scanning code"}\n\n'
            'event: token\ndata: {"text": "Partial "}\n\n'
            'event: result\ndata: {"answer": "Found command injection risk.", "findings": [{"severity": "HIGH", "file": "app.py", "line": 5, "title": "Avoid shell=True"}]}\n\n'
        )
        return _FakeSSEResponse(sse.encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    decision = RoutingDecision(
        selected_agent=AgentId.CODE_REVIEW,
        confidence=0.97,
        rationale="Code review query.",
        extracted_intent="security_review",
    )
    client = _FakeClient([_make_completion(content=decision.model_dump_json())])
    settings = Settings(
        api_key="test-xai-key",
        code_review_agent_api_url="himanshu-coderreview.centralindia.cloudapp.azure.com",
        code_review_agent_api_key="svc-key-123",
        code_review_agent_provider="gemini",
        code_review_agent_provider_key="prov-key-456",
        code_review_agent_repo_id="repo-1",
    )
    system = MultiAgentSystem(settings=settings, client=client)

    assert isinstance(system.specialists[AgentId.CODE_REVIEW], RemoteCodeReviewAgent)
    result = system.ask("Review this snippet")
    assert captured["url"] == "https://himanshu-coderreview.centralindia.cloudapp.azure.com/v1/agent/ask"
    assert captured["api_key"] == "svc-key-123"
    assert captured["provider"] == "gemini"
    assert captured["provider_key"] == "prov-key-456"
    assert captured["body"] == {"query": "Review this snippet", "mode": "qa", "repo_id": "repo-1"}
    assert result.fallback_used is False
    assert result.response is not None
    assert result.response.agent_name == "Code Review Agent (Remote)"
    assert "Found command injection risk." in result.response.answer
    assert "Avoid shell=True" in result.response.answer
    assert result.response.tool_calls[0].result["steps"] == ["Scanning code"]
    assert result.response.tool_calls[0].result["finding_count"] == 1


def test_remote_code_review_401_falls_back_to_local_agent(monkeypatch: Any) -> None:
    import io
    import urllib.error
    import urllib.request

    def _fake_urlopen(req: Any, timeout: float = 0) -> Any:
        raise urllib.error.HTTPError(
            url=req.full_url,
            code=401,
            msg="Unauthorized",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"detail":"Invalid API key"}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    decision = RoutingDecision(
        selected_agent=AgentId.CODE_REVIEW,
        confidence=0.96,
        rationale="Code review query.",
        extracted_intent="review_code",
    )
    client = _FakeClient(
        [
            _make_completion(content=decision.model_dump_json()),
            _make_completion(content="Reviewed by local Code Review fallback."),
        ]
    )
    settings = Settings(
        api_key="test-xai-key",
        code_review_agent_api_url="https://himanshu-coderreview.centralindia.cloudapp.azure.com/v1/agent/ask",
        code_review_agent_api_key="bad-key",
    )
    system = MultiAgentSystem(settings=settings, client=client)

    result = system.ask("Review this code")
    assert result.fallback_used is True
    assert "HTTP 401" in result.fallback_reason
    assert result.response is not None
    assert result.response.agent_name == "Code Review Agent (Local Fallback)"
    assert "local Code Review fallback" in result.response.answer
