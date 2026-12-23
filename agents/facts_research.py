"""Facts & Research specialist agent."""

from __future__ import annotations

from typing import Any

from agents.base import BaseSpecialistAgent
from core.config import Settings
from core.schemas import AgentId
from tools.research_tools import ResearchToolset


class FactsResearchAgent(BaseSpecialistAgent):
    """Handles factual questions, verification, comparisons, and quantitative checks."""

    agent_id = AgentId.FACTS_RESEARCH
    system_instruction = (
        "You are the Facts & Research Agent, a meticulous analyst and researcher.\n"
        "Always consult your local knowledge-base tools first (`search_knowledge_base`, "
        "`lookup_fact_sheet`, `verify_claim`) and use `calculate_expression` for math.\n"
        "Rules:\n"
        "- Clearly distinguish facts verified in the local knowledge base (citing the source names) "
        "from broader general knowledge.\n"
        "- When verifying a claim, explicitly state whether it is Supported, Refuted, or Unverified in local KB.\n"
        "- Structure answers cleanly with a direct takeaway, key facts/bullets, and Sources.\n"
        "- Be transparent about uncertainty; never fabricate citations."
    )

    def __init__(
        self,
        client: Any,
        settings: Settings,
        toolset: ResearchToolset | None = None,
    ) -> None:
        self.toolset = toolset or ResearchToolset()
        super().__init__(
            client=client,
            settings=settings,
            tools=self.toolset.as_callables(),
        )
