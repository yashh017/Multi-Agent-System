"""Unit tests for all four specialist toolsets."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.code_review_tools import CodeReviewToolset
from tools.hospitality_tools import HospitalityToolset
from tools.incident_tools import IncidentToolset
from tools.research_tools import ResearchToolset


class TestResearchTools:
    def test_search_knowledge_base_finds_jwst(self) -> None:
        tools = ResearchToolset()
        res = tools.search_knowledge_base("James Webb telescope launch")
        assert res["match_count"] >= 1
        assert res["results"][0]["id"] == "kb-jwst"

    def test_lookup_fact_sheet_and_verify_claim(self) -> None:
        tools = ResearchToolset()
        sheet = tools.lookup_fact_sheet("CRISPR")
        assert sheet["found"] is True
        claim = tools.verify_claim("JWST orbits the Earth")
        assert claim["status"] == "review_evidence_against_local_kb"
        assert claim["matched_topic"] == "James Webb Space Telescope"

    def test_safe_calculator_and_rejection(self) -> None:
        tools = ResearchToolset()
        ok = tools.calculate_expression("sqrt(144) + 2**5")
        assert ok["ok"] is True
        assert ok["result"] == 44.0

        blocked = tools.calculate_expression("__import__('os').system('echo hi')")
        assert blocked["ok"] is False


class TestHospitalityTools:
    def test_search_hotels_filters_price_and_rating(self) -> None:
        tools = HospitalityToolset()
        res = tools.search_hotels("Tokyo", max_price=250, min_rating=4.5)
        assert res["match_count"] == 1
        assert res["hotels"][0]["id"] == "HTL-TYO-01"

    def test_create_lookup_cancel_reservation_updates_inventory(self) -> None:
        tools = HospitalityToolset()
        before = tools.check_room_availability("HTL-TYO-01", "Deluxe")["rooms"]["Deluxe"]["available"]

        created = tools.create_reservation(
            hotel_id="HTL-TYO-01",
            guest_name="Ada Lovelace",
            check_in="2027-01-15",
            nights=3,
            room_type="Deluxe",
        )
        assert created["created"] is True
        booking_id = created["reservation"]["booking_id"]
        assert created["reservation"]["total_price_usd"] == 225 * 3

        during = tools.check_room_availability("HTL-TYO-01", "Deluxe")["rooms"]["Deluxe"]["available"]
        assert during == before - 1

        found = tools.lookup_reservation(booking_id)
        assert found["found"] is True

        cancelled = tools.cancel_reservation(booking_id)
        assert cancelled["cancelled"] is True
        assert cancelled["reservation"]["status"] == "CANCELLED"

        after = tools.check_room_availability("HTL-TYO-01", "Deluxe")["rooms"]["Deluxe"]["available"]
        assert after == before

    def test_recommend_dining(self) -> None:
        tools = HospitalityToolset()
        res = tools.recommend_dining("Tokyo", cuisine="ramen")
        assert res["match_count"] == 1
        assert res["recommendations"][0]["name"] == "Kuro Ramen Lab"


class TestCodeReviewTools:
    def test_ast_detects_syntax_error_and_issues(self) -> None:
        tools = CodeReviewToolset()
        bad_syntax = tools.analyze_python_syntax_and_ast("def broken(:\n    pass")
        assert bad_syntax["valid_python_syntax"] is False

        snippet = (
            "import os\n"
            "def foo(items=[]):\n"
            "    try:\n"
            "        return len(items)\n"
            "    except:\n"
            "        return 0\n"
        )
        analysis = tools.analyze_python_syntax_and_ast(snippet)
        assert analysis["valid_python_syntax"] is True
        finding_types = {f["type"] for f in analysis["findings"]}
        assert "unused_import" in finding_types
        assert "mutable_default_arg" in finding_types
        assert "bare_except" in finding_types

    def test_security_scanner_flags_sql_and_shell_injection(self) -> None:
        tools = CodeReviewToolset()
        snippet = (
            "def run(user_id, cmd):\n"
            "    q = f'SELECT * FROM users WHERE id = {user_id}'\n"
            "    return subprocess.check_output(cmd, shell=True)\n"
        )
        scan = tools.scan_security_issues(snippet)
        rules = {i["rule"] for i in scan["issues"]}
        assert "sql_injection_var" in rules
        assert "command_injection" in rules

    def test_metrics_and_style(self) -> None:
        tools = CodeReviewToolset()
        snippet = "# TODO: refactor\nprint('debug')\n"
        metrics = tools.calculate_code_metrics(snippet)
        assert metrics["todo_fixme_count"] == 1
        style = tools.check_style_patterns(snippet)
        assert style["note_count"] == 1


class TestIncidentTools:
    def test_classify_severity_and_runbook_search(self) -> None:
        tools = IncidentToolset()
        sev = tools.classify_severity(
            summary="Payments API outage",
            affected_users=12000,
            service_down=True,
        )
        assert sev["severity"] == "SEV1"

        rbs = tools.search_runbooks("DBPoolTimeout HTTP 503 database pool exhausted")
        assert rbs["match_count"] >= 1
        assert rbs["runbooks"][0]["id"] == "RB-DB-POOL"

    def test_parse_logs(self) -> None:
        tools = IncidentToolset()
        logs = (
            "2026-12-23 11:58:01 ERROR payments-api DBPoolTimeout 503\n"
            "2026-12-23 11:58:04 ERROR payments-api DBPoolTimeout 503\n"
            "2026-12-23 11:58:09 WARN payments-api retry queue=840\n"
        )
        parsed = tools.parse_error_logs(logs)
        assert parsed["total_lines"] == 3
        assert parsed["level_counts"]["ERROR"] == 2
        assert parsed["level_counts"]["WARN"] == 1
        assert parsed["http_error_codes"]["503"] == 2

    def test_ticket_lifecycle(self) -> None:
        tools = IncidentToolset()
        created = tools.create_incident_ticket(
            title="Payments 503 Outage",
            severity="SEV1",
            service="payments-api",
            summary="Connection pool exhausted.",
        )
        inc_id = created["incident"]["incident_id"]
        assert tools.list_active_incidents("SEV1")["active_count"] == 1

        updated = tools.update_incident_status(inc_id, "RESOLVED", "Pool scaled and recovered.")
        assert updated["updated"] is True
        assert updated["incident"]["status"] == "RESOLVED"
        assert len(updated["incident"]["timeline"]) == 2
        assert tools.list_active_incidents()["active_count"] == 0
