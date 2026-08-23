"""Central exception hierarchy for Ghemud AgentKit.

Every error raised by Ghemud AgentKit derives from :class:`GhemudAgentKitError`, so callers
can write a single ``except GhemudAgentKitError`` handler at their boundary while
still being able to distinguish failure classes precisely.

Design rules
------------
* Exceptions never carry raw secrets in their messages (see
  :mod:`ghemud_agentkit.schema.redaction` which sanitizes argument-bearing messages).
* Error classes map 1:1 onto the ``FailureKind`` classification used by the
  retry engine, so "what happened" and "should we retry" stay consistent.
* Internal invariant violations raise :class:`LifecycleError` or
  :class:`GhemudAgentKitError` subclasses *never* bare ``AssertionError`` so that
  operational bugs are distinguishable from tool/application failures.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ApprovalDeniedError",
    "ApprovalExpiredError",
    "ApprovalPendingError",
    "ApprovalTimeoutError",
    "ArgumentValidationError",
    "BudgetExceededError",
    "CancelledError",
    "DuplicateToolError",
    "GhemudAgentKitError",
    "InteroperabilityError",
    "InvalidToolNameError",
    "LifecycleError",
    "PolicyDeniedError",
    "RateLimitExceededError",
    "SandboxError",
    "SchemaGenerationError",
    "SecurityError",
    "StateError",
    "ToolExecutionError",
    "ToolNotFoundError",
    "ToolTimeoutError",
    "UnsupportedTypingError",
]


class GhemudAgentKitError(Exception):
    """Base class for all errors raised by Ghemud AgentKit."""

    def __init__(self, message: str, *, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        #: Structured, redacted context attached to the error for telemetry.
        self.context: dict[str, Any] = dict(context or {})


# ---------------------------------------------------------------------------
# Registration errors
# ---------------------------------------------------------------------------


class InvalidToolNameError(GhemudAgentKitError):
    """A tool name violates the naming rules (charset, length, namespace)."""


class DuplicateToolError(GhemudAgentKitError):
    """A tool with the same name is already registered and replace=False."""


class ToolNotFoundError(GhemudAgentKitError):
    """No tool with the requested name exists in the registry."""


# ---------------------------------------------------------------------------
# Schema & validation errors
# ---------------------------------------------------------------------------


class SchemaGenerationError(GhemudAgentKitError):
    """A tool's JSON Schema could not be generated from its type hints."""


class UnsupportedTypingError(SchemaGenerationError):
    """A type annotation cannot be represented as JSON Schema.

    Ghemud AgentKit refuses to silently emit a permissive ``{}`` schema for typing
    constructs it does not understand: an over-permissive schema would turn
    validation off for that parameter, which is a security regression.
    """


class ArgumentValidationError(GhemudAgentKitError):
    """Tool arguments (untrusted, model-produced) failed schema validation."""

    def __init__(
        self,
        message: str,
        *,
        errors: list[dict[str, Any]] | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, context=context)
        #: Machine-readable validation errors: ``{"path": ..., "message": ...}``.
        self.errors: list[dict[str, Any]] = errors or []


# ---------------------------------------------------------------------------
# Policy / approval errors
# ---------------------------------------------------------------------------


class PolicyDeniedError(GhemudAgentKitError):
    """The permission policy denied the invocation before any side effect.

    Policy denials are *fatal for the invocation* but not retryable: retrying
    a denied action would be an authorization-bypass attempt by another name.
    """

    def __init__(self, message: str, *, capabilities: list[str] | None = None) -> None:
        super().__init__(message, context={"capabilities": capabilities or []})
        self.capabilities = capabilities or []


class ApprovalDeniedError(PolicyDeniedError):
    """A human reviewer explicitly denied the approval request."""


class ApprovalExpiredError(PolicyDeniedError):
    """The approval decision expired before the invocation was dispatched."""

    def __init__(self, message: str = "approval decision expired") -> None:
        super().__init__(message)


class ApprovalPendingError(GhemudAgentKitError):
    """An approval request is still awaiting a decision."""


class ApprovalTimeoutError(PolicyDeniedError):
    """No approval decision arrived within the configured wait window."""


# ---------------------------------------------------------------------------
# Execution errors
# ---------------------------------------------------------------------------


class ToolExecutionError(GhemudAgentKitError):
    """The tool callable itself raised an application-level exception."""


class ToolTimeoutError(GhemudAgentKitError):
    """The tool exceeded its declared (or runtime default) timeout."""


class CancelledError(GhemudAgentKitError):
    """The invocation was cancelled before completion.

    Named ``CancelledError`` inside the ``ghemud_agentkit.errors`` namespace; it is
    *not* the same object as :class:`asyncio.CancelledError` but the runtime
    translates between the two at its boundaries.
    """


class BudgetExceededError(GhemudAgentKitError):
    """A time, cost, or tool-call budget was exhausted.

    Raised/resolved *before* dispatching further work. The error message never
    includes internal runtime state beyond the budget that was exceeded.
    """

    def __init__(self, message: str, *, budget: str, limit: float, consumed: float) -> None:
        super().__init__(
            message,
            context={"budget": budget, "limit": limit, "consumed": round(consumed, 6)},
        )
        self.budget = budget
        self.limit = limit
        self.consumed = consumed


class RateLimitExceededError(GhemudAgentKitError):
    """The tool's local rate limit (token bucket) is exhausted."""


# ---------------------------------------------------------------------------
# Infrastructure / boundary errors
# ---------------------------------------------------------------------------


class LifecycleError(GhemudAgentKitError):
    """An invalid lifecycle state transition was attempted (internal bug)."""


class StateError(GhemudAgentKitError):
    """The state store failed an operation (missing key, corrupted snapshot)."""


class SandboxError(GhemudAgentKitError):
    """A sandbox executor failed, was unavailable, or refused the request."""


class SecurityError(GhemudAgentKitError):
    """A guard (path jail, secret scanning, size limit) blocked the operation."""


class InteroperabilityError(GhemudAgentKitError):
    """An optional interop layer (MCP, provider SDK) is unusable.

    Raised when an adapter is requested but its optional dependency is not
    installed. The message always names the missing dependency and the extra
    that would install it, e.g. ``pip install "ghemud_agentkit[mcp]"``.
    """

    def __init__(self, message: str, *, missing_dependency: str | None = None) -> None:
        super().__init__(message, context={"missing_dependency": missing_dependency})
        self.missing_dependency = missing_dependency
