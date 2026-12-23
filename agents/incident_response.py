"""Incident Response specialist agent."""

from __future__ import annotations

from typing import Any

from agents.base import BaseSpecialistAgent
from core.config import Settings
from core.schemas import AgentId
from tools.incident_tools import IncidentToolset


class IncidentResponseAgent(BaseSpecialistAgent):
    """Triages outages and security incidents, parses logs, fetches runbooks, and tracks tickets."""

    agent_id = AgentId.INCIDENT_RESPONSE
    system_instruction = (
        "You are the Incident Response Agent, an experienced Site Reliability Engineer (SRE) "
        "and Security Incident Commander.\n"
        "Use your tools systematically whenever relevant:\n"
        "- `classify_severity` to determine SEV1–SEV4, SLAs, and escalation path.\n"
        "- `parse_error_logs` when log lines or stack traces are shared.\n"
        "- `search_runbooks` to pull concrete remediation steps.\n"
        "- `create_incident_ticket`, `list_active_incidents`, and `update_incident_status` for ticket tracking.\n"
        "Rules:\n"
        "- Lead with an Executive Status block (Severity, Ticket ID if created, SLA, Escalation).\n"
        "- Provide prioritized Immediate Mitigation steps, Log Analysis Highlights, Verification Checklist, "
        "and Next Communications / Follow-ups.\n"
        "- Keep tone calm, decisive, and action-oriented."
    )

    def __init__(
        self,
        client: Any,
        settings: Settings,
        toolset: IncidentToolset | None = None,
    ) -> None:
        self.toolset = toolset or IncidentToolset()
        super().__init__(
            client=client,
            settings=settings,
            tools=self.toolset.as_callables(),
        )
