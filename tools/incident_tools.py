"""Tools for the Incident Response Agent (severity triage, runbooks, log parsing, ticket tracking)."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

RUNBOOKS_PATH = Path(__file__).resolve().parent.parent / "data" / "runbooks.json"

_SLA_MAP: dict[str, dict[str, str]] = {
    "SEV1": {
        "response_sla": "5 minutes",
        "update_cadence": "Every 15 minutes",
        "escalation": "Incident Commander + Engineering VP + Affected Service Owners",
    },
    "SEV2": {
        "response_sla": "15 minutes",
        "update_cadence": "Every 30 minutes",
        "escalation": "On-Call Lead + Service Owner",
    },
    "SEV3": {
        "response_sla": "2 hours",
        "update_cadence": "Daily until resolved",
        "escalation": "Team On-Call Queue",
    },
    "SEV4": {
        "response_sla": "Next business day",
        "update_cadence": "As needed",
        "escalation": "Standard Backlog Ticket",
    },
}

_VALID_STATUSES = {"OPEN", "INVESTIGATING", "MITIGATED", "RESOLVED"}


def _load_runbooks() -> list[dict[str, Any]]:
    with RUNBOOKS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


class IncidentToolset:
    """Operational triage, runbook lookup, log parser, and stateful incident tracker."""

    def __init__(self, runbooks: list[dict[str, Any]] | None = None) -> None:
        self._runbooks = runbooks if runbooks is not None else _load_runbooks()
        self.reset()

    def reset(self) -> None:
        """Clear all session incident tickets."""
        self.incidents: dict[str, dict[str, Any]] = {}
        self._counter = 1000

    def classify_severity(
        self,
        summary: str,
        affected_users: int = 0,
        data_exposure: bool = False,
        service_down: bool = False,
    ) -> dict[str, Any]:
        """Classify an incident into SEV1-SEV4 with SLA and escalation targets.

        Args:
            summary: Short description of the incident symptoms.
            affected_users: Estimated number of impacted users (0 if unknown).
            data_exposure: True if sensitive data or credentials may be exposed.
            service_down: True if a critical service is completely unavailable.
        """
        lowered = summary.lower()
        critical_keywords = any(
            kw in lowered for kw in ("outage", "down", "breach", "ransomware", "leaked", "payment", "auth fail")
        )
        if data_exposure or (service_down and affected_users >= 1000) or affected_users >= 5000:
            severity = "SEV1"
        elif service_down or affected_users >= 100 or critical_keywords:
            severity = "SEV2"
        elif affected_users > 0 or any(kw in lowered for kw in ("slow", "latency", "degraded", "timeout", "warning")):
            severity = "SEV3"
        else:
            severity = "SEV4"

        return {
            "severity": severity,
            "summary": summary,
            "inputs": {
                "affected_users": affected_users,
                "data_exposure": data_exposure,
                "service_down": service_down,
            },
            **_SLA_MAP[severity],
        }

    def search_runbooks(self, query: str) -> dict[str, Any]:
        """Search operational and security incident runbooks matching the symptoms.

        Args:
            query: Keywords describing the failure (e.g. 'DBPoolTimeout 503', 'leaked API key', 'OOMKilled').
        """
        tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored: list[tuple[int, dict[str, Any]]] = []
        for rb in self._runbooks:
            kw_set = {k.lower() for k in rb["keywords"]}
            title_tokens = set(re.findall(r"[a-z0-9]+", rb["title"].lower()))
            score = len(tokens & kw_set) * 2 + len(tokens & title_tokens)
            if score > 0:
                scored.append((score, rb))
        scored.sort(key=lambda item: item[0], reverse=True)
        return {
            "query": query,
            "match_count": len(scored),
            "runbooks": [rb for _, rb in scored[:3]],
        }

    def parse_error_logs(self, log_text: str) -> dict[str, Any]:
        """Parse raw log lines to summarize severities, recurring errors, HTTP codes, and timestamps.

        Args:
            log_text: Multi-line log snippet to analyze.
        """
        lines = [ln.strip() for ln in log_text.splitlines() if ln.strip()]
        levels: Counter[str] = Counter()
        http_codes: Counter[str] = Counter()
        signatures: Counter[str] = Counter()
        timestamps: list[str] = []
        ips: set[str] = set()

        for line in lines:
            lvl_match = re.search(r"\b(CRITICAL|FATAL|ERROR|WARN|WARNING|INFO|DEBUG)\b", line, re.IGNORECASE)
            if lvl_match:
                levels[lvl_match.group(1).upper().replace("WARNING", "WARN")] += 1

            ts_match = re.search(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}", line)
            if ts_match:
                timestamps.append(ts_match.group(0))

            for code in re.findall(r"\b([45]\d{2})\b", line):
                http_codes[code] += 1

            for ip in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", line):
                ips.add(ip)

            # Normalize numbers/timestamps to group recurring log signatures.
            cleaned = re.sub(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}\S*", "", line)
            cleaned = re.sub(r"\b\d+\b", "<N>", cleaned).strip()
            if lvl_match and lvl_match.group(1).upper() in {"CRITICAL", "FATAL", "ERROR", "WARN", "WARNING"}:
                signatures[cleaned] += 1

        return {
            "total_lines": len(lines),
            "level_counts": dict(levels),
            "http_error_codes": dict(http_codes),
            "top_error_signatures": [
                {"signature": sig, "count": cnt}
                for sig, cnt in signatures.most_common(5)
            ],
            "first_timestamp": timestamps[0] if timestamps else None,
            "last_timestamp": timestamps[-1] if timestamps else None,
            "unique_ips": sorted(ips),
        }

    def create_incident_ticket(
        self,
        title: str,
        severity: str,
        service: str,
        summary: str,
    ) -> dict[str, Any]:
        """Create and record a new incident ticket in the session tracker.

        Args:
            title: Concise incident title.
            severity: One of 'SEV1', 'SEV2', 'SEV3', or 'SEV4'.
            service: Affected service or component name.
            summary: Short summary of impact and symptoms.
        """
        sev = severity.strip().upper()
        if sev not in _SLA_MAP:
            sev = "SEV3"
        self._counter += 1
        incident_id = f"INC-{self._counter}"
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ticket = {
            "incident_id": incident_id,
            "title": title.strip(),
            "severity": sev,
            "service": service.strip(),
            "status": "OPEN",
            "summary": summary.strip(),
            "created_at": now,
            "timeline": [{"timestamp": now, "status": "OPEN", "note": "Incident ticket opened."}],
        }
        self.incidents[incident_id] = ticket
        return {"created": True, "incident": ticket}

    def list_active_incidents(self, severity: str = "") -> dict[str, Any]:
        """List non-resolved incidents currently tracked in this session.

        Args:
            severity: Optional filter ('SEV1', 'SEV2', 'SEV3', or 'SEV4').
        """
        sev_filter = severity.strip().upper()
        active = [
            inc
            for inc in self.incidents.values()
            if inc["status"] != "RESOLVED"
            and (not sev_filter or inc["severity"] == sev_filter)
        ]
        return {"active_count": len(active), "incidents": active}

    def update_incident_status(
        self,
        incident_id: str,
        status: str,
        note: str = "",
    ) -> dict[str, Any]:
        """Update an incident ticket's lifecycle status and append a timeline entry.

        Args:
            incident_id: Ticket ID such as 'INC-1001'.
            status: New status ('OPEN', 'INVESTIGATING', 'MITIGATED', or 'RESOLVED').
            note: Optional progress note for the incident timeline.
        """
        key = incident_id.strip().upper()
        ticket = self.incidents.get(key)
        if ticket is None:
            return {"updated": False, "error": f"Incident '{incident_id}' not found."}
        new_status = status.strip().upper()
        if new_status not in _VALID_STATUSES:
            return {
                "updated": False,
                "error": f"Invalid status '{status}'. Must be one of {sorted(_VALID_STATUSES)}.",
            }
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ticket["status"] = new_status
        ticket["timeline"].append(
            {"timestamp": now, "status": new_status, "note": note.strip() or f"Status changed to {new_status}."}
        )
        return {"updated": True, "incident": ticket}

    def as_callables(self) -> list[Callable[..., Any]]:
        """Return the tool functions ready for Grok function-calling schemas."""
        return [
            self.classify_severity,
            self.search_runbooks,
            self.parse_error_logs,
            self.create_incident_ticket,
            self.list_active_incidents,
            self.update_incident_status,
        ]
