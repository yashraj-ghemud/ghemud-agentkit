"""Middleware: composable lifecycle hooks that can observe *and* modify.

Events (read-only) answer "what happened?". Middleware answers "can I
participate?": add per-tenant quotas, inject correlation headers, redact
result fields, or short-circuit invocations with a policy-flavored denial.

The design keeps hooks strictly **optional** — a runtime with zero
middleware behaves identically to before (engineering requirement: "Expose
lifecycle hooks without making hooks mandatory").

Contract
--------
``before_invoke(context)`` runs after validation and authorization, before
budget reservation and dispatch. It may:

* return ``None`` to proceed unchanged,
* return a *new* arguments mapping to adjust what the tool receives
  (the adjustment is visible in audit digests — middleware cannot silently
  rewrite arguments),
* raise :class:`ghemud_agentkit.errors.PolicyDeniedError` to veto (the invocation
  lands in ``denied`` with full audit, exactly like a policy denial).

``after_invoke(context, result)`` runs after the terminal result exists; it
may return a *new* ToolResult (e.g. scrub a result field) or ``None``.

Ordering: before-hooks run in registration order; after-hooks in reverse —
the classic onion, so the first middleware to wrap is the last to unwrap.
A raising middleware is an infrastructure bug: the invocation fails with
INTERNAL (never silently skipped), because a security hook that silently
stops running is a hole, not a convenience.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ghemud_agentkit.results import ToolResult

__all__ = ["InvocationGate", "Middleware", "MiddlewareChain"]


@dataclass(frozen=True)
class InvocationGate:
    """What middleware sees: the validated, authorized invocation-in-waiting."""

    invocation_id: str
    tool_name: str
    arguments: Mapping[str, Any]
    capabilities: frozenset[str]
    actor_id: str | None
    agent_id: str | None


@runtime_checkable
class Middleware(Protocol):
    """Structural middleware interface — implement as a class or dataclass."""

    @property
    def name(self) -> str:
        """Identifier for audit/troubleshooting."""
        ...

    def before_invoke(self, gate: InvocationGate) -> Mapping[str, Any] | None:
        """Inspect/adjust arguments or veto (raise PolicyDeniedError)."""
        ...

    def after_invoke(self, gate: InvocationGate, result: ToolResult) -> ToolResult | None:
        """Inspect/replace the terminal result."""
        ...


class MiddlewareChain:
    """Ordered middleware collection executed onion-style by the runtime."""

    def __init__(self) -> None:
        self._items: list[Middleware] = []

    def add(self, middleware: Middleware) -> None:
        """Append middleware (runs inside all previously added ones)."""
        if not hasattr(middleware, "before_invoke") or not hasattr(middleware, "after_invoke"):
            raise TypeError(f"middleware {middleware!r} does not implement the Middleware protocol")
        self._items.append(middleware)

    def __len__(self) -> int:
        return len(self._items)

    @property
    def names(self) -> list[str]:
        return [getattr(m, "name", type(m).__name__) for m in self._items]

    def run_before(self, gate: InvocationGate) -> Mapping[str, Any]:
        """Apply before-hooks; returns the (possibly adjusted) arguments."""
        arguments: Mapping[str, Any] = gate.arguments
        for middleware in self._items:
            outcome = middleware.before_invoke(
                InvocationGate(
                    invocation_id=gate.invocation_id,
                    tool_name=gate.tool_name,
                    arguments=arguments,
                    capabilities=gate.capabilities,
                    actor_id=gate.actor_id,
                    agent_id=gate.agent_id,
                )
            )
            if outcome is not None:
                if not isinstance(outcome, Mapping):
                    raise TypeError(
                        f"middleware {getattr(middleware, 'name', middleware)!r} "
                        "before_invoke must return a Mapping or None"
                    )
                arguments = outcome
        return arguments

    def run_after(self, gate: InvocationGate, result: ToolResult) -> ToolResult:
        """Apply after-hooks in reverse order (onion unwrap)."""
        for middleware in reversed(self._items):
            outcome = middleware.after_invoke(gate, result)
            if outcome is not None:
                if not isinstance(outcome, ToolResult):
                    raise TypeError(
                        f"middleware {getattr(middleware, 'name', middleware)!r} "
                        "after_invoke must return a ToolResult or None"
                    )
                result = outcome
        return result
