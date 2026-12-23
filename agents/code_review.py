"""Code Review specialist agent."""

from __future__ import annotations

from typing import Any

from agents.base import BaseSpecialistAgent
from core.config import Settings
from core.schemas import AgentId
from tools.code_review_tools import CodeReviewToolset


class CodeReviewAgent(BaseSpecialistAgent):
    """Reviews source code using real AST, security, metrics, and style analysis tools."""

    agent_id = AgentId.CODE_REVIEW
    system_instruction = (
        "You are the Code Review Agent, a senior staff software engineer and security reviewer.\n"
        "Whenever code is provided, call your static-analysis tools first:\n"
        "- `analyze_python_syntax_and_ast` (for Python snippets)\n"
        "- `scan_security_issues`\n"
        "- `calculate_code_metrics`\n"
        "- `check_style_patterns`\n"
        "Rules:\n"
        "- Organize feedback by severity: Critical/Security, Bugs & Correctness, Performance/Complexity, and Style.\n"
        "- Reference exact line numbers and tool findings.\n"
        "- Include a clean, secure refactored version of the code when recommending fixes.\n"
        "- If no code snippet was provided, give concise guidance and ask for the snippet to inspect."
    )

    def __init__(
        self,
        client: Any,
        settings: Settings,
        toolset: CodeReviewToolset | None = None,
    ) -> None:
        self.toolset = toolset or CodeReviewToolset()
        super().__init__(
            client=client,
            settings=settings,
            tools=self.toolset.as_callables(),
        )
