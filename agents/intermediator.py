"""Intermediator Agent (front-door analyzer, router, and multi-agent orchestrator)."""

from __future__ import annotations

import re
import time
from typing import Any

from agents.base import BaseSpecialistAgent
from agents.code_review import CodeReviewAgent
from agents.facts_research import FactsResearchAgent
from agents.hospitality import HospitalityAgent
from agents.incident_response import IncidentResponseAgent
from agents.remote_code_review import RemoteCodeReviewAgent
from agents.remote_facts_research import RemoteFactsResearchAgent
from core.config import Settings
from core.llm_client import create_grok_client
from core.registry import SPECIALIST_METADATA
from core.schemas import (
    AgentId,
    AgentResponse,
    OrchestrationResult,
    RoutingDecision,
    ToolCallRecord,
)
from tools.code_review_tools import CodeReviewToolset
from tools.hospitality_tools import HospitalityToolset
from tools.incident_tools import IncidentToolset
from tools.research_tools import ResearchToolset

_ROUTER_SYSTEM_INSTRUCTION = """You are the Intermediator Agent — the single front door for a 5-agent system.
Your job is to carefully analyze every user query, understand the intent and entities, and route it to EXACTLY ONE specialist agent:

1. `facts_research` (Facts & Research Agent)
   - Factual Q&A, scientific/historical/technical research, definitions, comparisons, claim verification, calculations, timelines.
2. `hospitality` (Hospitality Agent)
   - Hotel search, room availability, making/looking up/cancelling reservations, restaurant/dining recommendations, concierge & travel stays.
3. `code_review` (Code Review Agent)
   - Reviewing code snippets, finding bugs, security vulnerability scans, complexity/AST checks, refactoring, code style/PEP 8 advice.
4. `incident_response` (Incident Response Agent)
   - Production outages, 5xx spikes, error logs, alert triage, SEV classification, security breaches/leaked credentials, runbooks, incident tickets, postmortems.

Routing Rules:
- Always pick the single best `selected_agent`.
- Use recent conversation context to route short follow-up turns (e.g. "Book the Deluxe room there for 2 nights" -> `hospitality`, "Mark INC-1001 as mitigated" -> `incident_response`).
- When `selected_agent` is `facts_research`, you MUST choose `facts_mode`:
  - `"check"`: verifying a specific factual claim, checking whether a statement is true or false, busting a myth, or confirming a concrete date/figure/fact (e.g. "Verify whether JWST orbits the Earth", "Is it true that humans only use 10% of their brain?").
  - `"research"`: open-ended exploration, analytical or evidence-synthesis questions, comparisons, literature/topic overviews, explanations, or "does X improve Y?" questions (e.g. "Does homework improve school results?", "Explain how CRISPR works and its trade-offs").
- When `selected_agent` is NOT `facts_research`, set `facts_mode` to "".
- Only set `needs_clarification=True` when the message is genuinely ambiguous, empty, or does not fit any specialist without a quick clarifying question (e.g. bare "help me" or "something broke and also check my code and hotel").
- If `needs_clarification=False`, set `clarification_question` to an empty string "".
- Keep `rationale` to 1-2 crisp sentences explaining why you selected that agent (and `facts_mode` when applicable).
- Set `confidence` realistically between 0.0 and 1.0."""

# Explicit OpenAI/xAI strict JSON Schema for RoutingDecision (no $ref/$defs quirks).
_ROUTING_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "selected_agent": {
            "type": "string",
            "enum": [agent.value for agent in AgentId],
            "description": "The single specialist agent best suited to solve the query.",
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Confidence score between 0.0 and 1.0 in the routing choice.",
        },
        "rationale": {
            "type": "string",
            "description": "Concise explanation of why this specialist agent was chosen.",
        },
        "extracted_intent": {
            "type": "string",
            "description": "Short normalized summary of what the user wants to accomplish.",
        },
        "key_entities": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Relevant entities extracted from the query.",
        },
        "needs_clarification": {
            "type": "boolean",
            "description": "True only if the query is too vague to route reliably.",
        },
        "clarification_question": {
            "type": "string",
            "description": "Follow-up question when needs_clarification is true, else empty string.",
        },
        "facts_mode": {
            "type": "string",
            "enum": ["", "check", "research"],
            "description": (
                "When selected_agent is 'facts_research', choose 'check' for claim verification "
                "or 'research' for open-ended/analytical research. Otherwise empty string ''."
            ),
        },
    },
    "required": [
        "selected_agent",
        "confidence",
        "rationale",
        "extracted_intent",
        "key_entities",
        "needs_clarification",
        "clarification_question",
        "facts_mode",
    ],
    "additionalProperties": False,
}


class IntermediatorAgent:
    """Analyzes user queries and delegates each query to exactly one specialist."""

    def __init__(
        self,
        client: Any,
        settings: Settings,
        specialists: dict[AgentId, Any],
        *,
        local_facts_fallback: Any | None = None,
        local_code_review_fallback: Any | None = None,
        fallback_toolsets: dict[AgentId, Any] | None = None,
    ) -> None:
        self.client = client
        self.settings = settings
        self.specialists = specialists
        self.local_facts_fallback = local_facts_fallback
        self.local_code_review_fallback = local_code_review_fallback
        self.fallback_toolsets = fallback_toolsets or {}

    def _build_routing_prompt(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        if not history:
            return f"Analyze and route this user query:\n{query}"
        recent = history[-6:]
        formatted = "\n".join(
            f"{msg.get('role', 'user').capitalize()}: {msg.get('content', '')[:300]}"
            for msg in recent
        )
        return (
            f"Recent conversation context:\n{formatted}\n\n"
            f"Analyze and route the latest user query:\n{query}"
        )

    def analyze_and_route(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[RoutingDecision, float]:
        """Classify the user's query using Grok structured JSON schema output."""
        started = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.settings.model,
            messages=[
                {"role": "system", "content": _ROUTER_SYSTEM_INSTRUCTION},
                {"role": "user", "content": self._build_routing_prompt(query, history=history)},
            ],
            temperature=self.settings.router_temperature,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "routing_decision",
                    "strict": True,
                    "schema": _ROUTING_JSON_SCHEMA,
                },
            },
        )

        raw_text = (getattr(response.choices[0].message, "content", None) or "").strip()
        decision = RoutingDecision.model_validate_json(raw_text)
        routing_ms = round((time.perf_counter() - started) * 1000, 2)
        return decision, routing_ms

    def route_query(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[RoutingDecision, float, bool]:
        """Run only the Intermediator routing step.

        Returns:
            ``(decision, routing_latency_ms, clarification_only)``
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            decision = RoutingDecision(
                selected_agent=AgentId.FACTS_RESEARCH,
                confidence=0.0,
                rationale="No query text was provided.",
                extracted_intent="empty_input",
                needs_clarification=True,
                clarification_question=(
                    "Please enter a question—for example about research facts, hotels/dining, "
                    "a code review, or an incident/outage."
                ),
            )
            return decision, 0.0, True

        decision, routing_ms = self.analyze_and_route(cleaned_query, history=history)
        clarification_only = bool(
            decision.needs_clarification
            and decision.confidence < 0.65
            and decision.clarification_question.strip()
        )
        return decision, routing_ms, clarification_only

    def _invoke_specialist(
        self,
        specialist: Any,
        query: str,
        decision: RoutingDecision,
        history: list[dict[str, str]] | None,
        resolved_facts_mode: str | None,
    ) -> AgentResponse:
        if decision.selected_agent == AgentId.FACTS_RESEARCH and resolved_facts_mode:
            if isinstance(specialist, RemoteFactsResearchAgent):
                response = specialist.run(
                    query,
                    routing=decision,
                    history=history,
                    mode=resolved_facts_mode,
                )
            else:
                mode_hint = (
                    "[Selected mode: Fact Check — focus on verifying the claim directly and stating whether it is Supported, Refuted, or Unverified.]"
                    if resolved_facts_mode == "check"
                    else "[Selected mode: Research — provide a thorough, well-structured research synthesis with key facts and sources.]"
                )
                response = specialist.run(
                    f"{mode_hint}\n\n{query}",
                    routing=decision,
                    history=history,
                )
        else:
            response = specialist.run(
                query,
                routing=decision,
                history=history,
            )

        if response is None or not (getattr(response, "answer", "") or "").strip():
            raise RuntimeError("Specialist returned an empty response.")
        return response

    def _run_offline_fallback(
        self,
        query: str,
        decision: RoutingDecision,
    ) -> tuple[str, list[ToolCallRecord]]:
        """Best-effort read-only local fallback when both specialist and backup LLM fail."""
        agent_id = decision.selected_agent
        meta = SPECIALIST_METADATA[agent_id]
        toolset = self.fallback_toolsets.get(agent_id)
        records: list[ToolCallRecord] = []
        sections: list[str] = [
            f"The **{meta.name}** and backup LLM are currently unavailable. "
            "Here is what I could gather using local offline tools:"
        ]

        if toolset is not None:
            try:
                if agent_id == AgentId.FACTS_RESEARCH:
                    res = toolset.search_knowledge_base(query, max_results=3)
                    records.append(
                        ToolCallRecord(
                            tool_name="search_knowledge_base",
                            arguments={"query": query},
                            result=res,
                        )
                    )
                    if res.get("results"):
                        for item in res["results"]:
                            facts = "\n".join(f"  - {fact}" for fact in item["facts"])
                            sources = ", ".join(item["sources"])
                            sections.append(
                                f"**{item['topic']}** ({item['category']})\n"
                                f"{item['summary']}\n{facts}\n*Sources: {sources}*"
                            )
                    else:
                        topics = ", ".join(res.get("available_topics", []))
                        sections.append(
                            f"No matching local knowledge base entries found. Available topics: {topics}."
                        )

                elif agent_id == AgentId.HOSPITALITY:
                    lowered = query.lower()
                    known_cities = sorted({h["city"] for h in toolset.hotels})
                    matched_city = next((c for c in known_cities if c.lower() in lowered), "")
                    res = toolset.search_hotels(city=matched_city)
                    records.append(
                        ToolCallRecord(
                            tool_name="search_hotels",
                            arguments={"city": matched_city},
                            result=res,
                        )
                    )
                    hotels = res.get("hotels", [])[:5]
                    if hotels:
                        lines = [
                            f"- **{h['name']}** (`{h['id']}`) — {h['city']}, ⭐ {h['rating']}, from ${h['starting_price_usd']}/night"
                            for h in hotels
                        ]
                        sections.append("**Available Hotels**\n" + "\n".join(lines))
                    else:
                        sections.append(f"Available demo cities: {', '.join(known_cities)}.")

                elif agent_id == AgentId.CODE_REVIEW:
                    fenced = re.search(r"```(?:\w+)?\s*\n(.*?)\n```", query, flags=re.DOTALL)
                    snippet = fenced.group(1) if fenced else query
                    sec = toolset.scan_security_issues(snippet)
                    ast_info = toolset.analyze_python_syntax_and_ast(snippet)
                    records.extend(
                        [
                            ToolCallRecord(
                                tool_name="scan_security_issues",
                                arguments={"code": "<snippet>"},
                                result=sec,
                            ),
                            ToolCallRecord(
                                tool_name="analyze_python_syntax_and_ast",
                                arguments={"code": "<snippet>"},
                                result=ast_info,
                            ),
                        ]
                    )
                    lines = []
                    for issue in sec.get("issues", []):
                        lines.append(
                            f"- **[{issue['severity']}]** Line {issue['line']} (`{issue['rule']}`): {issue['recommendation']}"
                        )
                    if not ast_info.get("valid_python_syntax", True):
                        err = ast_info.get("error", {})
                        lines.append(
                            f"- **[SyntaxError]** Line {err.get('line')}: {err.get('message')}"
                        )
                    for finding in ast_info.get("findings", []):
                        lines.append(
                            f"- **[AST]** Line {finding['line']} (`{finding['type']}`): {finding['message']}"
                        )
                    sections.append(
                        "**Static Analysis Findings**\n" + ("\n".join(lines) if lines else "No automated issues detected.")
                    )

                elif agent_id == AgentId.INCIDENT_RESPONSE:
                    sev = toolset.classify_severity(summary=query)
                    rbs = toolset.search_runbooks(query)
                    records.extend(
                        [
                            ToolCallRecord(
                                tool_name="classify_severity",
                                arguments={"summary": query},
                                result=sev,
                            ),
                            ToolCallRecord(
                                tool_name="search_runbooks",
                                arguments={"query": query},
                                result=rbs,
                            ),
                        ]
                    )
                    sections.append(
                        f"**Preliminary Triage:** `{sev['severity']}` | Response SLA: {sev['response_sla']} | Escalation: {sev['escalation']}"
                    )
                    if rbs.get("runbooks"):
                        rb = rbs["runbooks"][0]
                        steps = "\n".join(f"- {step}" for step in rb["immediate_actions"])
                        sections.append(f"**Matching Runbook: {rb['title']} (`{rb['id']}`)**\n{steps}")
            except Exception as tool_exc:
                records.append(
                    ToolCallRecord(
                        tool_name="offline_fallback",
                        arguments={"agent": agent_id.value},
                        error=f"{type(tool_exc).__name__}: {tool_exc}",
                    )
                )

        if len(sections) == 1:
            sections.append("Please retry in a moment or check your API/network configuration.")
        return "\n\n".join(sections), records

    def _run_fallback(
        self,
        query: str,
        decision: RoutingDecision,
        history: list[dict[str, str]] | None,
        error_reason: str,
    ) -> AgentResponse:
        """Fallback to Intermediator direct LLM response, then offline local tools."""
        meta = SPECIALIST_METADATA[decision.selected_agent]
        started = time.perf_counter()

        try:
            messages: list[dict[str, str]] = [
                {
                    "role": "system",
                    "content": (
                        f"You are the Intermediator Agent acting as a temporary backup because "
                        f"the {meta.name} could not handle this request right now. "
                        "Give a clear, accurate, concise answer directly to the user. "
                        "Be transparent about any information you cannot verify live (such as real-time "
                        "room bookings or ticket creation)."
                    ),
                }
            ]
            if history:
                for msg in history[-6:]:
                    role = msg.get("role", "user")
                    if role in ("user", "assistant"):
                        messages.append(
                            {"role": role, "content": str(msg.get("content", ""))[:500]}
                        )
            messages.append({"role": "user", "content": query})

            resp = self.client.chat.completions.create(
                model=self.settings.model,
                messages=messages,
                temperature=self.settings.specialist_temperature,
            )
            answer = (getattr(resp.choices[0].message, "content", None) or "").strip()
            if not answer:
                raise RuntimeError("Backup LLM returned an empty response.")
            return AgentResponse(
                agent_id=decision.selected_agent,
                agent_name=f"Intermediator Fallback ({meta.name})",
                answer=answer,
                tool_calls=[],
                model=self.settings.model,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except Exception:
            offline_answer, records = self._run_offline_fallback(query, decision)
            return AgentResponse(
                agent_id=decision.selected_agent,
                agent_name=f"Offline Local Fallback ({meta.name})",
                answer=offline_answer,
                tool_calls=records,
                model="local-fallback",
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )

    def dispatch(
        self,
        query: str,
        decision: RoutingDecision,
        routing_latency_ms: float = 0.0,
        history: list[dict[str, str]] | None = None,
        facts_mode: str | None = None,
    ) -> OrchestrationResult:
        """Execute the selected specialist with automatic fallback if it stops responding."""
        cleaned_query = query.strip()
        dispatch_started = time.perf_counter()
        meta = SPECIALIST_METADATA[decision.selected_agent]

        resolved_facts_mode: str | None = None
        if decision.selected_agent == AgentId.FACTS_RESEARCH:
            raw_mode = (facts_mode or decision.facts_mode or "").strip().lower()
            if raw_mode in {"check", "fact", "facts", "fact_check", "fact-check", "verify"}:
                resolved_facts_mode = "check"
            elif raw_mode in {"research", "deep_research", "deep-research"}:
                resolved_facts_mode = "research"
            else:
                resolved_facts_mode = "research"

        fallback_used = False
        errors: list[str] = []
        agent_response: AgentResponse | None = None

        specialist = self.specialists.get(decision.selected_agent)
        if specialist is None:
            errors.append(f"{meta.name} is not registered or unavailable.")
        else:
            try:
                agent_response = self._invoke_specialist(
                    specialist,
                    cleaned_query,
                    decision,
                    history,
                    resolved_facts_mode,
                )
            except Exception as exc:
                errors.append(f"{meta.name} failed ({type(exc).__name__}: {exc})")

        # Tier 1 fallback: if a remote specialist failed, try its built-in local equivalent.
        tier1_fallback = (
            self.local_facts_fallback
            if decision.selected_agent == AgentId.FACTS_RESEARCH
            else self.local_code_review_fallback
            if decision.selected_agent == AgentId.CODE_REVIEW
            else None
        )
        if (
            agent_response is None
            and tier1_fallback is not None
            and specialist is not tier1_fallback
        ):
            fallback_used = True
            try:
                local_resp = self._invoke_specialist(
                    tier1_fallback,
                    cleaned_query,
                    decision,
                    history,
                    resolved_facts_mode,
                )
                agent_response = local_resp.model_copy(
                    update={"agent_name": f"{meta.name} (Local Fallback)"}
                )
            except Exception as local_exc:
                errors.append(
                    f"Local {meta.name} fallback failed ({type(local_exc).__name__}: {local_exc})"
                )

        # Tier 2 / Tier 3 fallback: Intermediator direct LLM -> offline read-only local tools.
        if agent_response is None:
            fallback_used = True
            agent_response = self._run_fallback(
                cleaned_query,
                decision=decision,
                history=history,
                error_reason=" | ".join(errors),
            )

        specialist_ms = round((time.perf_counter() - dispatch_started) * 1000, 2)
        return OrchestrationResult(
            user_query=cleaned_query,
            routing=decision,
            response=agent_response,
            clarification_only=False,
            facts_mode=resolved_facts_mode,
            fallback_used=fallback_used,
            fallback_reason=" | ".join(errors) if fallback_used else "",
            routing_latency_ms=routing_latency_ms,
            total_latency_ms=round(routing_latency_ms + specialist_ms, 2),
        )

    def handle_query(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        facts_mode: str | None = None,
    ) -> OrchestrationResult:
        """Analyze a query, optionally ask for clarification, or delegate to one specialist."""
        decision, routing_ms, clarification_only = self.route_query(query, history=history)
        if clarification_only:
            return OrchestrationResult(
                user_query=query.strip() if query.strip() else query,
                routing=decision,
                response=None,
                clarification_only=True,
                routing_latency_ms=routing_ms,
                total_latency_ms=routing_ms,
            )
        return self.dispatch(
            query,
            decision=decision,
            routing_latency_ms=routing_ms,
            history=history,
            facts_mode=facts_mode,
        )


class MultiAgentSystem:
    """Facade owning shared stateful toolsets and all 5 agents."""

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        research_tools: ResearchToolset | None = None,
        hospitality_tools: HospitalityToolset | None = None,
        code_review_tools: CodeReviewToolset | None = None,
        incident_tools: IncidentToolset | None = None,
        facts_research_agent: Any | None = None,
        code_review_agent: Any | None = None,
    ) -> None:
        self.settings = settings
        self.client = client if client is not None else create_grok_client(settings)

        self.research_tools = research_tools or ResearchToolset()
        self.hospitality_tools = hospitality_tools or HospitalityToolset()
        self.code_review_tools = code_review_tools or CodeReviewToolset()
        self.incident_tools = incident_tools or IncidentToolset()

        local_facts_agent = FactsResearchAgent(
            self.client, self.settings, self.research_tools
        )
        if facts_research_agent is not None:
            selected_facts_agent: Any = facts_research_agent
        elif (
            self.settings.has_remote_facts_agent
            and self.settings.facts_agent_api_url
            and self.settings.facts_agent_api_key
        ):
            selected_facts_agent = RemoteFactsResearchAgent(
                api_url=self.settings.facts_agent_api_url,
                api_key=self.settings.facts_agent_api_key,
                timeout=self.settings.facts_agent_timeout,
                auth_header=self.settings.facts_agent_auth_header,
                auth_prefix=self.settings.facts_agent_auth_prefix,
            )
        else:
            selected_facts_agent = local_facts_agent

        local_code_review_agent = CodeReviewAgent(
            self.client, self.settings, self.code_review_tools
        )
        if code_review_agent is not None:
            selected_code_review_agent: Any = code_review_agent
        elif (
            self.settings.has_remote_code_review_agent
            and self.settings.code_review_agent_api_url
            and self.settings.code_review_agent_api_key
        ):
            selected_code_review_agent = RemoteCodeReviewAgent(
                api_url=self.settings.code_review_agent_api_url,
                api_key=self.settings.code_review_agent_api_key,
                timeout=self.settings.code_review_agent_timeout,
                auth_header=self.settings.code_review_agent_auth_header,
                auth_prefix=self.settings.code_review_agent_auth_prefix,
                provider=self.settings.code_review_agent_provider,
                provider_key=self.settings.code_review_agent_provider_key,
                repo_id=self.settings.code_review_agent_repo_id,
                mode=self.settings.code_review_agent_mode,
            )
        else:
            selected_code_review_agent = local_code_review_agent

        self.specialists: dict[AgentId, BaseSpecialistAgent | Any] = {
            AgentId.FACTS_RESEARCH: selected_facts_agent,
            AgentId.HOSPITALITY: HospitalityAgent(
                self.client, self.settings, self.hospitality_tools
            ),
            AgentId.CODE_REVIEW: selected_code_review_agent,
            AgentId.INCIDENT_RESPONSE: IncidentResponseAgent(
                self.client, self.settings, self.incident_tools
            ),
        }
        self.intermediator = IntermediatorAgent(
            client=self.client,
            settings=self.settings,
            specialists=self.specialists,
            local_facts_fallback=local_facts_agent,
            local_code_review_fallback=local_code_review_agent,
            fallback_toolsets={
                AgentId.FACTS_RESEARCH: self.research_tools,
                AgentId.HOSPITALITY: self.hospitality_tools,
                AgentId.CODE_REVIEW: self.code_review_tools,
                AgentId.INCIDENT_RESPONSE: self.incident_tools,
            },
        )

    def route(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[RoutingDecision, float, bool]:
        """Classify a query with the Intermediator without executing the specialist yet."""
        return self.intermediator.route_query(query, history=history)

    def dispatch(
        self,
        query: str,
        decision: RoutingDecision,
        routing_latency_ms: float = 0.0,
        history: list[dict[str, str]] | None = None,
        facts_mode: str | None = None,
    ) -> OrchestrationResult:
        """Execute a previously routed specialist (optionally specifying Facts & Research mode)."""
        return self.intermediator.dispatch(
            query,
            decision=decision,
            routing_latency_ms=routing_latency_ms,
            history=history,
            facts_mode=facts_mode,
        )

    def ask(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        facts_mode: str | None = None,
    ) -> OrchestrationResult:
        """Send a user query through the Intermediator Agent."""
        return self.intermediator.handle_query(query, history=history, facts_mode=facts_mode)

    def reset_demo_state(self) -> None:
        """Reset stateful mock stores (reservations and incident tickets)."""
        self.hospitality_tools.reset()
        self.incident_tools.reset()
