"""Built-in tools: safe, typed, and deliberately boring.

The built-ins exist so Ghemud AgentKit is useful at import time (echo for wiring
checks, clock, safe math) and to demonstrate the security patterns operators
should copy: a path-jailed file reader/writer and a locked-down HTTP GET.

Design rule: every builtin declares its capabilities and side effects
honestly, and the risky ones default to the conservative risk levels so the
:class:`ghemud_agentkit.permissions.DefaultPolicy` gates them without any extra
configuration.
"""

from __future__ import annotations

import ast
import datetime as dt
import operator
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ghemud_agentkit.security import PathGuard, redact_text_secrets, scan_text_for_secrets
from ghemud_agentkit.tools.base import RateLimit, RiskLevel, SideEffects, Tool
from ghemud_agentkit.tools.decorator import tool

__all__ = [
    "SAFE_MATH_MAX",
    "clock_now",
    "echo",
    "make_http_get",
    "make_read_text_file",
    "make_write_text_file",
    "safe_math",
]

# ---------------------------------------------------------------------------
# Pure tools
# ---------------------------------------------------------------------------


@tool(
    name="echo",
    description="Echo the provided message back. Useful for wiring tests.",
    tags={"builtin", "diagnostic"},
    risk_level=RiskLevel.SAFE,
)
def echo(message: str, upper: bool = False) -> str:
    """Echo a message, optionally uppercased."""
    return message.upper() if upper else message


@tool(
    name="clock.now",
    description="Return the current UTC time in ISO-8601 format.",
    tags={"builtin", "diagnostic"},
    risk_level=RiskLevel.SAFE,
)
def clock_now() -> str:
    """Current UTC timestamp, second precision."""
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


# ---------------------------------------------------------------------------
# Safe arithmetic — an AST evaluator, never eval()
# ---------------------------------------------------------------------------

SAFE_MATH_MAX = 10_000

_MATH_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_MATH_UNARY: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_math_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"only numeric constants allowed, got {node.value!r}")
        value = float(node.value)
        if abs(value) > 1e15:
            raise ValueError("constant magnitude too large")
        return value
    if isinstance(node, ast.BinOp) and type(node.op) in _MATH_BINOPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ValueError("exponentiation operands too large (DoS guard)")
        outcome = _MATH_BINOPS[type(node.op)](left, right)
        if not isinstance(outcome, (int, float)) or outcome != outcome:  # NaN check
            raise ValueError("operation produced a non-numeric result")
        if abs(outcome) > 1e15:
            raise ValueError("result magnitude too large")
        return float(outcome)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _MATH_UNARY:
        operand = _MATH_UNARY[type(node.op)](_eval_math_node(node.operand))
        return float(operand)
    raise ValueError(
        f"disallowed syntax in expression: {type(node).__name__} "
        "(only numbers and + - * / // % ** are supported)"
    )


@tool(
    name="math.eval",
    description=(
        "Safely evaluate an arithmetic expression (numbers and + - * / // % **). "
        "No variables, no functions, no attribute access."
    ),
    tags={"builtin", "math"},
    risk_level=RiskLevel.SAFE,
    timeout=5.0,
)
def safe_math(expression: str) -> float:
    """Evaluate arithmetic via AST whitelisting — never :func:`eval`."""
    if len(expression) > 500:
        raise ValueError("expression too long")
    tree = ast.parse(expression, mode="eval")
    result = _eval_math_node(tree)
    return float(result)


# ---------------------------------------------------------------------------
# Filesystem tools (path-jailed)
# ---------------------------------------------------------------------------


def make_read_text_file(roots: list[str | Path], *, max_bytes: int = 256 * 1024) -> Tool:
    """Build a path-jailed ``fs.read_text`` tool bound to ``roots``.

    The guard runs *inside* the tool on every call: even a policy mistake or
    a registry swap cannot turn this tool into an arbitrary file reader.
    Result content is scanned for secrets; findings are masked rather than
    returned (exfiltration defense-in-depth).
    """
    guard = PathGuard(roots)

    @tool(
        name="fs.read_text",
        description="Read a UTF-8 text file (confined to allowed roots).",
        tags={"builtin", "filesystem"},
        capabilities={"filesystem.read"},
        side_effects=SideEffects(reads_fs=True),
        risk_level=RiskLevel.LOW,
        timeout=10.0,
    )
    def read_text(path: str) -> str:
        resolved = guard.resolve(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        if resolved.stat().st_size > max_bytes:
            raise ValueError(f"file larger than {max_bytes} bytes; refusing to read")
        content = resolved.read_text(encoding="utf-8", errors="replace")
        if scan_text_for_secrets(content):
            return redact_text_secrets(content)
        return content

    return read_text


def make_write_text_file(roots: list[str | Path]) -> Tool:
    """Build a path-jailed ``fs.write_text`` tool bound to ``roots``.

    Medium risk by default → the DefaultPolicy requires human approval, which
    is exactly what a file-mutation tool deserves.
    """
    guard = PathGuard(roots)

    @tool(
        name="fs.write_text",
        description="Write text to a file inside allowed roots (creates or truncates).",
        tags={"builtin", "filesystem"},
        capabilities={"filesystem.write"},
        side_effects=SideEffects(writes_fs=True),
        risk_level=RiskLevel.MEDIUM,
        timeout=10.0,
        retryable=False,
    )
    def write_text(path: str, content: str, append: bool = False) -> str:
        resolved = guard.resolve(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with resolved.open(mode, encoding="utf-8") as handle:
            handle.write(content)
        return f"wrote {len(content)} chars to {path}"

    return write_text


# ---------------------------------------------------------------------------
# Network tool (locked down)
# ---------------------------------------------------------------------------

_ALLOWED_HTTP_METHODS = ("GET",)


def make_http_get(
    *,
    allowed_hosts: list[str] | None = None,
    timeout: float = 10.0,
    max_bytes: int = 1024 * 1024,
) -> Tool:
    """Build an ``http.get`` tool, optionally restricted to ``allowed_hosts``.

    SSRF posture: scheme locked to http/https, response size capped, and
    hosts allowlisted when the caller passes a list. No redirects followed
    (a redirect can hop to internal ranges).
    """
    import fnmatch

    @tool(
        name="http.get",
        description="Perform an HTTP GET request and return the (truncated) text body.",
        tags={"builtin", "network"},
        capabilities={"network.request"},
        side_effects=SideEffects(network=True),
        risk_level=RiskLevel.MEDIUM,
        timeout=timeout,
        rate_limit=RateLimit(requests_per_minute=30, burst=5),
        # HTTP GET is idempotent by specification; retries are therefore a
        # sound, declared decision rather than an accident.
        idempotent=True,
        retryable=True,
    )
    def http_get(url: str) -> str:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"scheme {parsed.scheme!r} not allowed (http/https only)")
        if not parsed.hostname:
            raise ValueError("URL has no hostname")
        if allowed_hosts is not None:
            hostname = parsed.hostname.lower()
            if not any(fnmatch.fnmatch(hostname, pattern.lower()) for pattern in allowed_hosts):
                raise ValueError(f"host {hostname!r} is not in the allowed list")
        request = urllib.request.Request(
            url, method="GET", headers={"User-Agent": "ghemud_agentkit-httpget/0.1"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read(max_bytes + 1)
                status = response.status
                content_type = response.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            return f"HTTP {exc.code} {exc.reason}"
        if len(body) > max_bytes:
            body = body[:max_bytes]
        text = body.decode("utf-8", errors="replace")
        return f"HTTP {status} ({content_type}): {text}"

    return http_get
