"""Shared Pydantic schemas for routing, tool tracing, and agent responses."""

from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class AgentId(str, Enum):
    """Identifiers for the four specialist agents handled by the intermediator."""

    FACTS_RESEARCH = "facts_research"
    HOSPITALITY = "hospitality"
    CODE_REVIEW = "code_review"
    INCIDENT_RESPONSE = "incident_response"


class RoutingDecision(BaseModel):
    """Structured decision produced by the Intermediator Agent."""

    selected_agent: AgentId = Field(
        description=(
            "The single specialist agent best suited to solve the user's query: "
            "'facts_research', 'hospitality', 'code_review', or 'incident_response'."
        )
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0 in the routing choice.",
    )
    rationale: str = Field(
        description="Concise explanation of why this specialist agent was chosen."
    )
    extracted_intent: str = Field(
        description="Short normalized summary of what the user wants to accomplish."
    )
    key_entities: list[str] = Field(
        default_factory=list,
        description="Relevant entities extracted from the query (city, date, service, language, etc.).",
    )
    needs_clarification: bool = Field(
        default=False,
        description=(
            "True only if the query is too vague or unrelated to route reliably without "
            "asking a quick follow-up question."
        ),
    )
    clarification_question: str = Field(
        default="",
        description="Follow-up question to ask the user when needs_clarification is True.",
    )
    facts_mode: str = Field(
        default="",
        description=(
            "For 'facts_research' queries only: 'check' for claim verification/fact-checking "
            "or 'research' for open-ended/analytical research questions; '' otherwise."
        ),
    )


class ToolCallRecord(BaseModel):
    """Trace record capturing a single specialist tool invocation."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: str | None = None
    duration_ms: float = 0.0


class AgentResponse(BaseModel):
    """Output returned by a specialist agent after processing a query."""

    agent_id: AgentId
    agent_name: str
    answer: str
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    model: str
    latency_ms: float = 0.0


class OrchestrationResult(BaseModel):
    """End-to-end result returned by the Intermediator Agent."""

    user_query: str
    routing: RoutingDecision
    response: AgentResponse | None = None
    clarification_only: bool = False
    facts_mode: str | None = None
    fallback_used: bool = False
    fallback_reason: str = ""
    routing_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
