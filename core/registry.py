"""Central metadata registry for all 5 agents in the system."""

from __future__ import annotations

from dataclasses import dataclass
from core.schemas import AgentId


@dataclass(frozen=True, slots=True)
class AgentMetadata:
    """Display metadata and routing description for an agent."""

    key: str
    name: str
    icon: str
    color: str
    short_description: str
    capabilities: tuple[str, ...]
    sample_prompt: str


INTERMEDIATOR_META = AgentMetadata(
    key="intermediator",
    name="Intermediator Agent",
    icon="🧭",
    color="#6366F1",
    short_description="Front-door analyzer & router that directs every query to one specialist.",
    capabilities=(
        "Intent & entity extraction",
        "Confidence-scored specialist routing",
        "Context-aware follow-up handling",
        "Clarification on ambiguous queries",
    ),
    sample_prompt="Help me figure out what I need—is it research, travel, code, or an outage?",
)

SPECIALIST_METADATA: dict[AgentId, AgentMetadata] = {
    AgentId.FACTS_RESEARCH: AgentMetadata(
        key=AgentId.FACTS_RESEARCH.value,
        name="Facts & Research Agent",
        icon="🔎",
        color="#0EA5E9",
        short_description="Answers factual, scientific, historical, and analytical questions with citations.",
        capabilities=(
            "Curated knowledge base search",
            "Structured fact-sheet lookups",
            "Claim verification against sources",
            "Safe quantitative calculations",
        ),
        sample_prompt=(
            "What is the James Webb Space Telescope, when was it launched, "
            "and verify whether it orbits the Earth?"
        ),
    ),
    AgentId.HOSPITALITY: AgentMetadata(
        key=AgentId.HOSPITALITY.value,
        name="Hospitality Agent",
        icon="🏨",
        color="#10B981",
        short_description="Handles hotel searches, room availability, bookings, cancellations, and dining.",
        capabilities=(
            "Hotel & room availability search",
            "Create, inspect, and cancel bookings",
            "Dining & cuisine recommendations",
            "Concierge & stay planning",
        ),
        sample_prompt=(
            "Find me a hotel in Tokyo under $250/night with at least a 4.5 rating "
            "and recommend a good ramen spot nearby."
        ),
    ),
    AgentId.CODE_REVIEW: AgentMetadata(
        key=AgentId.CODE_REVIEW.value,
        name="Code Review Agent",
        icon="🛠️",
        color="#F59E0B",
        short_description="Reviews code for bugs, security vulnerabilities, complexity, and style issues.",
        capabilities=(
            "Python AST & syntax analysis",
            "Security vulnerability scanning",
            "Complexity & code metrics",
            "Style & refactoring guidance",
        ),
        sample_prompt=(
            "Please review this Python function for security and bugs:\n\n"
            "```python\n"
            "import subprocess, sqlite3\n\n"
            "def run_user_query(user_id, cmd):\n"
            "    conn = sqlite3.connect('app.db')\n"
            "    q = f'SELECT * FROM users WHERE id = {user_id}'\n"
            "    rows = conn.execute(q).fetchall()\n"
            "    out = subprocess.check_output(cmd, shell=True)\n"
            "    return rows, out\n"
            "```"
        ),
    ),
    AgentId.INCIDENT_RESPONSE: AgentMetadata(
        key=AgentId.INCIDENT_RESPONSE.value,
        name="Incident Response Agent",
        icon="🚨",
        color="#EF4444",
        short_description="Triages outages and security incidents, parses logs, pulls runbooks, and tracks tickets.",
        capabilities=(
            "SEV1–SEV4 severity classification",
            "Error log parsing & anomaly summary",
            "Operational & security runbook lookup",
            "Incident ticket creation & tracking",
        ),
        sample_prompt=(
            "Our payments API is down for 12,000 users with 503 errors! "
            "Classify severity, open an incident ticket, pull the runbook, and analyze these logs:\n"
            "2026-12-23 11:58:01 ERROR payments-api DBPoolTimeout: connection pool exhausted (50/50)\n"
            "2026-12-23 11:58:04 ERROR payments-api HTTP 503 Service Unavailable\n"
            "2026-12-23 11:58:07 ERROR payments-api DBPoolTimeout: connection pool exhausted (50/50)\n"
            "2026-12-23 11:58:12 WARN payments-api retry queue depth=840"
        ),
    ),
}
