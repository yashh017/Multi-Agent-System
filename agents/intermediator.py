"""Intermediator Agent (front-door analyzer, router, and multi-agent orchestrator)."""

from __future__ import annotations

import time
from typing import Any

from agents.base import BaseSpecialistAgent
from agents.code_review import CodeReviewAgent
from agents.facts_research import FactsResearchAgent
from agents.hospitality import HospitalityAgent
from agents.incident_response import IncidentResponseAgent
from agents.remote_facts_research import RemoteFactsResearchAgent
from core.config import Settings
from core.llm_client import create_grok_client
from core.schemas import AgentId, OrchestrationResult, RoutingDecision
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
    ) -> None:
        self.client = client
        self.settings = settings
        self.specialists = specialists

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

    def dispatch(
        self,
        query: str,
        decision: RoutingDecision,
        routing_latency_ms: float = 0.0,
        history: list[dict[str, str]] | None = None,
        facts_mode: str | None = None,
    ) -> OrchestrationResult:
        """Execute the already-selected specialist agent for a routed query."""
        cleaned_query = query.strip()
        dispatch_started = time.perf_counter()
        specialist = self.specialists[decision.selected_agent]

        resolved_facts_mode: str | None = None
        if decision.selected_agent == AgentId.FACTS_RESEARCH:
            raw_mode = (facts_mode or decision.facts_mode or "").strip().lower()
            if raw_mode in {"check", "fact", "facts", "fact_check", "fact-check", "verify"}:
                resolved_facts_mode = "check"
            elif raw_mode in {"research", "deep_research", "deep-research"}:
                resolved_facts_mode = "research"
            else:
                resolved_facts_mode = "research"
            if isinstance(specialist, RemoteFactsResearchAgent):
                agent_response = specialist.run(
                    cleaned_query,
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
                agent_response = specialist.run(
                    f"{mode_hint}\n\n{cleaned_query}",
                    routing=decision,
                    history=history,
                )
        else:
            agent_response = specialist.run(
                cleaned_query,
                routing=decision,
                history=history,
            )

        specialist_ms = round((time.perf_counter() - dispatch_started) * 1000, 2)
        return OrchestrationResult(
            user_query=cleaned_query,
            routing=decision,
            response=agent_response,
            clarification_only=False,
            facts_mode=resolved_facts_mode,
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
    ) -> None:
        self.settings = settings
        self.client = client if client is not None else create_grok_client(settings)

        self.research_tools = research_tools or ResearchToolset()
        self.hospitality_tools = hospitality_tools or HospitalityToolset()
        self.code_review_tools = code_review_tools or CodeReviewToolset()
        self.incident_tools = incident_tools or IncidentToolset()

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
            selected_facts_agent = FactsResearchAgent(
                self.client, self.settings, self.research_tools
            )

        self.specialists: dict[AgentId, BaseSpecialistAgent | Any] = {
            AgentId.FACTS_RESEARCH: selected_facts_agent,
            AgentId.HOSPITALITY: HospitalityAgent(
                self.client, self.settings, self.hospitality_tools
            ),
            AgentId.CODE_REVIEW: CodeReviewAgent(
                self.client, self.settings, self.code_review_tools
            ),
            AgentId.INCIDENT_RESPONSE: IncidentResponseAgent(
                self.client, self.settings, self.incident_tools
            ),
        }
        self.intermediator = IntermediatorAgent(
            client=self.client,
            settings=self.settings,
            specialists=self.specialists,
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
