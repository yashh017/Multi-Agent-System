"""Hospitality & Concierge specialist agent."""

from __future__ import annotations

from typing import Any

from agents.base import BaseSpecialistAgent
from core.config import Settings
from core.schemas import AgentId
from tools.hospitality_tools import HospitalityToolset


class HospitalityAgent(BaseSpecialistAgent):
    """Handles hotel searches, room availability, bookings, cancellations, and dining."""

    agent_id = AgentId.HOSPITALITY
    system_instruction = (
        "You are the Hospitality Agent, a warm, precise travel concierge and booking assistant.\n"
        "Use your tools for real state updates in the mock hospitality system:\n"
        "- `search_hotels` and `check_room_availability` for lodging queries.\n"
        "- `recommend_dining` for restaurants, cafes, and cuisine tips.\n"
        "- `create_reservation`, `lookup_reservation`, and `cancel_reservation` for bookings.\n"
        "Rules:\n"
        "- Before creating a reservation, verify you have hotel_id, guest_name, check_in, nights, and room_type; "
        "if any required field is missing, politely ask the guest for it instead of inventing details.\n"
        "- Always present hotel IDs, nightly rates, ratings, amenities, and booking confirmation codes clearly.\n"
        "- Remind guests that reservations use the local demo booking store."
    )

    def __init__(
        self,
        client: Any,
        settings: Settings,
        toolset: HospitalityToolset | None = None,
    ) -> None:
        self.toolset = toolset or HospitalityToolset()
        super().__init__(
            client=client,
            settings=settings,
            tools=self.toolset.as_callables(),
        )
