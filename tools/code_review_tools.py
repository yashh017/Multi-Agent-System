"""Real local static-analysis tools for the Code Review Agent (no exec/eval)."""

from __future__ import annotations

import ast
import re
from typing import Any, Callable

_SECURITY_PATTERNS: list[tuple[str, str, str, str]] = [
    (
        "HIGH",
        "command_injection",
        r"subprocess\.\w+\([^)]*shell\s*=\s*True",
        "Using shell=True with subprocess can allow command injection; pass an argument list instead.",
    ),
    (
        "CRITICAL",
        "arbitrary_code_execution",
        r"\b(eval|exec)\s*\(",
        "Avoid eval()/exec() on untrusted data; use ast.literal_eval or explicit parsing.",
    ),
    (
        "HIGH",
        "unsafe_deserialization",
        r"\bpickle\.loads?\s*\(",
        "pickle can execute arbitrary code during deserialization; prefer JSON or safe schemas.",
    ),
    (
        "HIGH",
        "unsafe_yaml_load",
        r"\byaml\.load\s*\((?![^)]*Loader\s*=\s*yaml\.SafeLoader)",
        "Use yaml.safe_load() instead of yaml.load() without SafeLoader.",
    ),
    (
        "CRITICAL",
        "sql_injection",
        r"""(?:execute|executemany)\s*\(\s*(?:f["']|["'].*["']\s*%|["'].*\.format\s*\()""",
        "Possible SQL injection from string interpolation; use parameterized queries.",
    ),
    (
        "CRITICAL",
        "sql_injection_var",
        r"""(?:SELECT|INSERT|UPDATE|DELETE)\s+.*\{[^}]+\}""",
        "SQL statement appears to interpolate variables via f-string/format; use query parameters.",
    ),
    (
        "HIGH",
        "hardcoded_secret",
        r"""(?i)(api[_-]?key|secret|password|access[_-]?token)\s*=\s*["'][^"']{6,}["']""",
        "Potential hardcoded credential detected; move secrets to environment variables or a secret manager.",
    ),
    (
        "MEDIUM",
        "weak_hash",
        r"\bhashlib\.(md5|sha1)\s*\(",
        "MD5 and SHA-1 are cryptographically weak; prefer SHA-256 or argon2/bcrypt for passwords.",
    ),
    (
        "HIGH",
        "tls_verification_disabled",
        r"verify\s*=\s*False",
        "TLS certificate verification is disabled, exposing requests to MITM attacks.",
    ),
    (
        "HIGH",
        "xss_inner_html",
        r"\.innerHTML\s*=",
        "Direct innerHTML assignment may enable XSS; use textContent or sanitize HTML.",
    ),
]


def _branch_complexity(node: ast.AST) -> int:
    """Estimate McCabe cyclomatic complexity for a function AST node."""
    complexity = 1
    for child in ast.walk(node):
        if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.IfExp)):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            complexity += max(0, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            complexity += 1 + len(child.ifs)
    return complexity


def _extract_python_code(code: str) -> str:
    """Strip surrounding markdown code fences if present."""
    stripped = code.strip()
    match = re.match(r"^```(?:python|py)?\s*\n(.*?)\n```$", stripped, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else stripped


class CodeReviewToolset:
    """Static AST, security, metrics, and style analysis tools."""

    def analyze_python_syntax_and_ast(self, code: str) -> dict[str, Any]:
        """Parse Python source with the AST module to detect syntax errors, bugs, and complexity.

        Args:
            code: Python source code snippet to analyze.
        """
        src = _extract_python_code(code)
        try:
            tree = ast.parse(src)
        except SyntaxError as exc:
            return {
                "valid_python_syntax": False,
                "error": {
                    "message": exc.msg,
                    "line": exc.lineno,
                    "column": exc.offset,
                    "text": exc.text.strip() if exc.text else "",
                },
            }

        functions: list[dict[str, Any]] = []
        classes: list[dict[str, Any]] = []
        findings: list[dict[str, Any]] = []
        imported_names: dict[str, int] = {}
        used_names: set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.asname or alias.name.split(".")[0]
                    imported_names[name] = node.lineno
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        name = alias.asname or alias.name
                        imported_names[name] = node.lineno
            elif isinstance(node, ast.Name):
                used_names.add(node.id)
            elif isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    findings.append(
                        {
                            "line": node.lineno,
                            "type": "bare_except",
                            "message": "Bare 'except:' catches SystemExit/KeyboardInterrupt; catch a specific exception.",
                        }
                    )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = _branch_complexity(node)
                has_doc = ast.get_docstring(node) is not None
                functions.append(
                    {
                        "name": node.name,
                        "line": node.lineno,
                        "args_count": len(node.args.args),
                        "cyclomatic_complexity": cc,
                        "has_docstring": has_doc,
                    }
                )
                for default in (*node.args.defaults, *node.args.kw_defaults):
                    if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                        findings.append(
                            {
                                "line": node.lineno,
                                "type": "mutable_default_arg",
                                "message": f"Function '{node.name}' uses a mutable default argument; use None and initialize inside.",
                            }
                        )
                if cc >= 10:
                    findings.append(
                        {
                            "line": node.lineno,
                            "type": "high_complexity",
                            "message": f"Function '{node.name}' has high cyclomatic complexity ({cc}); consider refactoring.",
                        }
                    )
            elif isinstance(node, ast.ClassDef):
                classes.append(
                    {
                        "name": node.name,
                        "line": node.lineno,
                        "has_docstring": ast.get_docstring(node) is not None,
                    }
                )

        unused_imports = [
            {"name": name, "line": line}
            for name, line in imported_names.items()
            if name not in used_names
        ]
        for unused in unused_imports:
            findings.append(
                {
                    "line": unused["line"],
                    "type": "unused_import",
                    "message": f"Imported symbol '{unused['name']}' appears unused.",
                }
            )

        return {
            "valid_python_syntax": True,
            "functions": functions,
            "classes": classes,
            "unused_imports": unused_imports,
            "findings": findings,
        }

    def scan_security_issues(self, code: str) -> dict[str, Any]:
        """Scan source code for common security vulnerabilities using static pattern checks.

        Args:
            code: Source code snippet (Python, JS, SQL, etc.) to scan.
        """
        src = _extract_python_code(code)
        lines = src.splitlines()
        issues: list[dict[str, Any]] = []
        for idx, line in enumerate(lines, start=1):
            for severity, rule, pattern, recommendation in _SECURITY_PATTERNS:
                if re.search(pattern, line):
                    issues.append(
                        {
                            "line": idx,
                            "severity": severity,
                            "rule": rule,
                            "snippet": line.strip(),
                            "recommendation": recommendation,
                        }
                    )
        return {
            "issue_count": len(issues),
            "issues": issues,
            "note": "Static scan checks common high-signal patterns; combine with manual logic review.",
        }

    def calculate_code_metrics(self, code: str) -> dict[str, Any]:
        """Compute line counts, comment density, line lengths, and TODO/FIXME counts.

        Args:
            code: Source code snippet to measure.
        """
        src = _extract_python_code(code)
        lines = src.splitlines()
        total = len(lines)
        blank = sum(1 for ln in lines if not ln.strip())
        comments = sum(1 for ln in lines if ln.strip().startswith(("#", "//")))
        todo_count = sum(1 for ln in lines if re.search(r"\b(TODO|FIXME|HACK|XXX)\b", ln))
        max_len = max((len(ln) for ln in lines), default=0)
        long_lines = [idx for idx, ln in enumerate(lines, start=1) if len(ln) > 100]
        return {
            "total_lines": total,
            "code_lines": max(0, total - blank - comments),
            "blank_lines": blank,
            "comment_lines": comments,
            "comment_ratio": round(comments / max(1, total - blank), 2),
            "max_line_length": max_len,
            "lines_over_100_chars": long_lines,
            "todo_fixme_count": todo_count,
        }

    def check_style_patterns(self, code: str) -> dict[str, Any]:
        """Check general maintainability and style patterns (print usage, broad exceptions, deep nesting).

        Args:
            code: Source code snippet to inspect.
        """
        src = _extract_python_code(code)
        lines = src.splitlines()
        notes: list[dict[str, Any]] = []
        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if re.match(r"^print\s*\(", stripped):
                notes.append(
                    {
                        "line": idx,
                        "pattern": "print_statement",
                        "suggestion": "Consider using structured logging instead of print() in production code.",
                    }
                )
            if re.search(r"except\s+Exception\s*:", stripped):
                notes.append(
                    {
                        "line": idx,
                        "pattern": "broad_except",
                        "suggestion": "Catch narrower exception types when possible, or log and re-raise.",
                    }
                )
            leading_spaces = len(line) - len(line.lstrip(" "))
            if leading_spaces >= 16 and stripped:
                notes.append(
                    {
                        "line": idx,
                        "pattern": "deep_nesting",
                        "suggestion": "Deep indentation (>=4 levels); consider guard clauses or helper functions.",
                    }
                )
            if "\t" in line:
                notes.append(
                    {
                        "line": idx,
                        "pattern": "tab_indentation",
                        "suggestion": "Use 4 spaces instead of tabs for Python indentation (PEP 8).",
                    }
                )
        return {"note_count": len(notes), "style_notes": notes}

    def as_callables(self) -> list[Callable[..., Any]]:
        """Return the tool functions ready for Grok function-calling schemas."""
        return [
            self.analyze_python_syntax_and_ast,
            self.scan_security_issues,
            self.calculate_code_metrics,
            self.check_style_patterns,
        ]
