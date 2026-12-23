"""Tools for the Facts & Research Agent (local KB search, fact sheets, claim checks, safe math)."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from pathlib import Path
from typing import Any, Callable

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "does", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "what", "when", "where", "which", "who", "why", "with", "about",
}

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _tokenize(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 1 and tok not in _STOP_WORDS
    }


def _load_kb() -> list[dict[str, Any]]:
    with DATA_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _SAFE_FUNCS.get(node.func.id)
        if func is None:
            raise ValueError(f"Unsupported function: {node.func.id}")
        args = [_eval_ast_node(a) for a in node.args]
        return float(func(*args))
    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


class ResearchToolset:
    """Provides local knowledge retrieval, claim checking, and safe math tools."""

    def __init__(self, kb_entries: list[dict[str, Any]] | None = None) -> None:
        self._kb = kb_entries if kb_entries is not None else _load_kb()

    def _score_entry(self, query_tokens: set[str], entry: dict[str, Any]) -> int:
        topic_tokens = _tokenize(entry["topic"])
        body_tokens = _tokenize(
            " ".join([entry["category"], entry["summary"], *entry["facts"]])
        )
        return len(query_tokens & topic_tokens) * 3 + len(query_tokens & body_tokens)

    def search_knowledge_base(self, query: str, max_results: int = 3) -> dict[str, Any]:
        """Search the curated local knowledge base for relevant facts and sources.

        Args:
            query: Topic, keywords, or question to search for.
            max_results: Maximum number of matching entries to return (1-5).
        """
        limit = max(1, min(int(max_results), 5))
        q_tokens = _tokenize(query)
        scored: list[tuple[int, dict[str, Any]]] = []
        for entry in self._kb:
            score = self._score_entry(q_tokens, entry)
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda item: item[0], reverse=True)
        matches = [
            {
                "id": entry["id"],
                "topic": entry["topic"],
                "category": entry["category"],
                "relevance_score": score,
                "summary": entry["summary"],
                "facts": entry["facts"],
                "sources": entry["sources"],
            }
            for score, entry in scored[:limit]
        ]
        return {
            "query": query,
            "match_count": len(matches),
            "results": matches,
            "available_topics": [e["topic"] for e in self._kb] if not matches else [],
        }

    def lookup_fact_sheet(self, topic: str) -> dict[str, Any]:
        """Retrieve the full structured fact sheet for a specific topic.

        Args:
            topic: Name or partial title of the topic (e.g. 'James Webb Space Telescope').
        """
        needle = topic.strip().lower()
        for entry in self._kb:
            if needle in entry["topic"].lower() or needle in entry["id"].lower():
                return {"found": True, "fact_sheet": entry}
        search = self.search_knowledge_base(topic, max_results=1)
        if search["results"]:
            return {"found": True, "fact_sheet": search["results"][0]}
        return {
            "found": False,
            "message": f"No local fact sheet found for '{topic}'.",
            "available_topics": [e["topic"] for e in self._kb],
        }

    def verify_claim(self, claim: str) -> dict[str, Any]:
        """Check a factual claim against the curated local knowledge base.

        Args:
            claim: Statement to verify (e.g. 'JWST orbits the Earth').
        """
        claim_tokens = _tokenize(claim)
        matches = self.search_knowledge_base(claim, max_results=2)["results"]
        if not matches:
            return {
                "claim": claim,
                "status": "unverified_in_local_kb",
                "confidence": 0.0,
                "note": "No matching entry exists in the local curated knowledge base.",
                "evidence": [],
            }

        top = matches[0]
        all_evidence = " ".join([top["summary"], *top["facts"]])
        negation_hint = any(
            word in claim.lower() for word in ("not ", "never ", "no ", "false")
        )
        overlap_ratio = len(claim_tokens & _tokenize(all_evidence)) / max(
            1, len(claim_tokens)
        )
        return {
            "claim": claim,
            "status": "review_evidence_against_local_kb",
            "matched_topic": top["topic"],
            "token_overlap": round(overlap_ratio, 2),
            "contains_negation": negation_hint,
            "relevant_facts": top["facts"],
            "sources": top["sources"],
            "note": (
                "Compare the claim carefully against the exact retrieved facts below, "
                "paying attention to negations and numeric values."
            ),
        }

    def calculate_expression(self, expression: str) -> dict[str, Any]:
        """Safely evaluate a mathematical expression (supports +, -, *, /, **, sqrt, log, sin, cos, pi, e).

        Args:
            expression: Mathematical expression string, e.g. 'sqrt(144) + 2**5'.
        """
        try:
            tree = ast.parse(expression.strip(), mode="eval")
            value = _eval_ast_node(tree)
            return {"expression": expression, "result": value, "ok": True}
        except Exception as exc:
            return {"expression": expression, "ok": False, "error": str(exc)}

    def as_callables(self) -> list[Callable[..., Any]]:
        """Return the tool functions ready for Grok function-calling schemas."""
        return [
            self.search_knowledge_base,
            self.lookup_fact_sheet,
            self.verify_claim,
            self.calculate_expression,
        ]
