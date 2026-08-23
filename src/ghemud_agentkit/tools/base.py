"""Tool model: declarations, context, and the base class.

A *tool* in Ghemud AgentKit is a callable plus a **declaration** of what it needs and
what it does:

* an input schema (usually inferred from type hints),
* the capabilities exercising it requires (``filesystem.write`` …),
* declared side effects (pure? network? spawns processes?),
* operational metadata (timeout, idempotency, retryability, rate limits).

The declaration is not documentation — it is *enforced configuration*. The
runtime reads it to decide policy evaluation, retry eligibility, concurrency
placement, and what appears in the audit trail. If a tool lies in its
declaration (marks a network call ``pure``), the runtime cannot detect that
lie; the docs call this out as the author-trust boundary.

Tool functions receive **keyword arguments only**, validated against the
schema. A tool may additionally declare an injected context parameter:

.. code-block:: python

    @tool(capabilities={"filesystem.write"}, timeout=5.0)
    def append_note(ctx: ToolContext, path: str, text: str) -> str:
        ...

The ``ctx`` parameter is supplied by the runtime, excluded from the
model-visible schema, and provides cancellation, per-invocation state, and
structured logging.
"""

from __future__ import annotations

import logging
import re
from abc import ABC
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Any

from ghemud_agentkit.capabilities import validate_capability
from ghemud_agentkit.errors import InvalidToolNameError
from ghemud_agentkit.schema.generation import SCHEMA_GENERATOR_VERSION


def asyncio_to_thread(
    func: Callable[..., Any], ctx: ToolContext, **kwargs: Any
) -> Coroutine[Any, Any, Any]:
    """Offload a sync call to a worker thread (Python >= 3.9)."""
    import asyncio

    return asyncio.to_thread(func, ctx, **kwargs)


__all__ = [
    "CONTEXT_PARAM_NAMES",
    "Example",
    "RateLimit",
    "RiskLevel",
    "SideEffects",
    "Tool",
    "ToolContext",
    "ToolSpec",
    "validate_tool_name",
]


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
_MAX_TOOL_NAME_LEN = 96


def validate_tool_name(name: str) -> None:
    """Validate a tool name: lowercase dotted identifier, <= 96 chars.

    Names like ``fs.read_file`` or ``search_web`` are valid; ``ReadFile``,
    ``fs..read``, ``fs-read`` are not. Stability matters because names appear
    in policies and persisted audit records — a name that could silently
    change case or separators would break both.
    """
    if not isinstance(name, str):
        raise InvalidToolNameError(f"tool name must be a string, got {type(name).__name__}")
    if len(name) > _MAX_TOOL_NAME_LEN:
        raise InvalidToolNameError(f"tool name too long (>{_MAX_TOOL_NAME_LEN}): {name[:24]}…")
    if not _TOOL_NAME_RE.match(name):
        raise InvalidToolNameError(
            f"invalid tool name {name!r}: expected lowercase identifier with optional "
            "dot-separated namespaces, e.g. 'fs.read_file'"
        )


# ---------------------------------------------------------------------------
# Declarations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SideEffects:
    """Declared side-effect profile of a tool.

    ``pure`` tools (all flags False) are freely retryable and schedulable.
    Every other flag documents a class of observable effect the permission
    system can reason about.
    """

    reads_fs: bool = False
    writes_fs: bool = False
    network: bool = False
    spawns_processes: bool = False
    reads_secrets: bool = False
    external: bool = False  # effects beyond the host: payments, email, …

    @property
    def is_pure(self) -> bool:
        return not any(
            (
                self.reads_fs,
                self.writes_fs,
                self.network,
                self.spawns_processes,
                self.reads_secrets,
                self.external,
            )
        )

    def as_dict(self) -> dict[str, bool]:
        return {
            "reads_fs": self.reads_fs,
            "writes_fs": self.writes_fs,
            "network": self.network,
            "spawns_processes": self.spawns_processes,
            "reads_secrets": self.reads_secrets,
            "external": self.external,
        }


class RiskLevel(int):
    """Coarse risk classification used by default policies and approvals.

    Ordered: ``SAFE < LOW < MEDIUM < HIGH < CRITICAL``. The default policy
    requires human approval for ``HIGH`` and ``CRITICAL`` tools.
    """

    SAFE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    def __str__(self) -> str:  # pragma: no cover - trivial
        return _RISK_NAMES.get(int(self), f"risk-{int(self)}")


_RISK_NAMES = {
    0: "safe",
    1: "low",
    2: "medium",
    3: "high",
    4: "critical",
}


@dataclass(frozen=True)
class RateLimit:
    """Local token-bucket rate limit declaration.

    ``requests_per_minute`` and ``burst`` define the bucket: it starts full at
    ``burst`` tokens and refills continuously at ``requests_per_minute / 60``
    tokens per second. This is a *local* limit — it protects the host from a
    runaway agent loop, it is not a distributed quota system.
    """

    requests_per_minute: float
    burst: int = 1


@dataclass(frozen=True)
class Example:
    """A usage example embedded in tool discovery output."""

    args: Mapping[str, Any]
    description: str = ""
    returns: Any = None


@dataclass(frozen=True)
class ToolSpec:
    """The complete, immutable declaration of a tool.

    Instances are frozen and safe to share across threads and tasks; schema
    digests are computed lazily and cached by the registry.
    """

    name: str
    description: str
    args_schema: Mapping[str, Any] = field(default_factory=dict)
    returns_schema: Mapping[str, Any] | None = None
    tags: frozenset[str] = frozenset()
    capabilities: frozenset[str] = frozenset()
    side_effects: SideEffects = field(default_factory=SideEffects)
    risk_level: int = RiskLevel.LOW
    timeout: float | None = None
    idempotent: bool = False
    retryable: bool = False
    rate_limit: RateLimit | None = None
    examples: tuple[Example, ...] = ()
    version: str = "1.0.0"
    schema_version: int = SCHEMA_GENERATOR_VERSION
    secret_fields: frozenset[str] = frozenset()
    author: str | None = None

    def __post_init__(self) -> None:
        validate_tool_name(self.name)
        for capability in self.capabilities:
            validate_capability(capability)
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError(f"timeout must be positive, got {self.timeout}")
        if not self.idempotent and self.retryable:
            raise ValueError(
                f"tool {self.name!r} declares retryable=True without idempotent=True: "
                "retries of non-idempotent tools must be an explicit, documented decision "
                "(set idempotent=True and prove it, or drop retryable)"
            )
        if self.risk_level not in _RISK_NAMES:
            raise ValueError(f"unknown risk level {self.risk_level!r}")

    def discovery_document(self) -> dict[str, Any]:
        """The model-facing capability document for this tool.

        Contains name, description, schema, and examples — never side-effect
        internals, timeouts, or policy metadata. Keeping the discovery
        document small and stable reduces both token cost and the surface a
        prompt injection can exploit.
        """
        doc: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": dict(self.args_schema),
        }
        if self.returns_schema:
            doc["returns"] = dict(self.returns_schema)
        if self.examples:
            doc["examples"] = [
                {
                    "args": dict(example.args),
                    "description": example.description,
                    **({"returns": example.returns} if example.returns is not None else {}),
                }
                for example in self.examples
            ]
        return doc

    def digest(self) -> str:
        """Stable digest of the discovery document (schema consistency proof).

        The same digest computed on both sides of any boundary (local
        discovery vs MCP exposure vs persisted policy) proves the schemas
        are byte-identical — drift is detectable, not assumed away.
        """
        import hashlib

        from ghemud_agentkit.schema.generation import canonical_schema_json

        return hashlib.sha256(
            canonical_schema_json(self.discovery_document()).encode("utf-8")
        ).hexdigest()

    def summary(self) -> dict[str, Any]:
        """Operator-facing summary (CLI ``inspect``): everything except schemas."""
        return {
            "name": self.name,
            "description": self.description,
            "capabilities": sorted(self.capabilities),
            "side_effects": self.side_effects.as_dict(),
            "risk_level": str(RiskLevel(self.risk_level)),
            "timeout": self.timeout,
            "idempotent": self.idempotent,
            "retryable": self.retryable,
            "rate_limit": (
                {
                    "requests_per_minute": self.rate_limit.requests_per_minute,
                    "burst": self.rate_limit.burst,
                }
                if self.rate_limit
                else None
            ),
            "tags": sorted(self.tags),
            "version": self.version,
            "author": self.author,
            "secret_fields": sorted(self.secret_fields),
        }


# ---------------------------------------------------------------------------
# Runtime-injected context
# ---------------------------------------------------------------------------

#: Parameter names recognized as the injected context (schema-excluded).
CONTEXT_PARAM_NAMES = frozenset({"ctx", "context"})


class CancellationHandle:
    """Cooperative cancellation signal shared by the runtime and the tool."""

    __slots__ = ("_flag",)

    def __init__(self) -> None:
        self._flag = False

    @property
    def cancelled(self) -> bool:
        return self._flag

    def cancel(self) -> None:
        self._flag = True

    def raise_if_cancelled(self) -> None:
        """Raise ``asyncio.CancelledError`` if cancellation was requested.

        Tools are encouraged (but not required) to call this inside long
        loops. Hard cancellation of thread-offloaded sync tools is not
        possible in Python; this handle is the cooperative escape hatch and
        the docs are explicit about that limitation.
        """
        if self._flag:
            import asyncio

            raise asyncio.CancelledError()


@dataclass(frozen=True)
class ToolContext:
    """Everything a tool may legitimately need from the runtime.

    Deliberately small: tools must not reach into registries, policies, or
    the event bus — those would let a (possibly injected) tool escalate.
    """

    invocation_id: str
    tool_name: str
    attempt: int
    deadline: float | None
    cancellation: CancellationHandle
    state: Any = None  # StateStore view scoped to this invocation
    metadata: Mapping[str, Any] = field(default_factory=dict)
    logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger("ghemud_agentkit.tool")
    )

    def remaining_timeout(self, *, now: float | None = None) -> float | None:
        """Seconds left until the invocation deadline, or None if unbounded."""
        if self.deadline is None:
            return None
        import time

        current = now if now is not None else time.monotonic()
        return max(0.0, self.deadline - current)


# ---------------------------------------------------------------------------
# Tool abstraction
# ---------------------------------------------------------------------------


class Tool(ABC):
    """Base class / structural type for all tools.

    Subclass this for class-based tools, or use :func:`ghemud_agentkit.tool` to wrap
    plain functions. Implementations must be stateless across invocations;
    per-invocation state belongs on :class:`ToolContext`.

    Execution model: implement :meth:`run` for synchronous logic — the
    runtime offloads it to a bounded worker thread automatically, so a
    blocking tool can never stall the event loop. Override :meth:`arun` only
    when the tool is natively asynchronous (I/O via asyncio, etc.). The
    runtime always enters through ``arun``.
    """

    #: Declared specification. Class-level attribute or property.
    spec: ToolSpec

    def run(self, ctx: ToolContext, **kwargs: Any) -> Any:
        """Synchronous execution with validated keyword arguments.

        The default implementation raises :class:`NotImplementedError`;
        synchronous tools must implement this and leave :meth:`arun` alone.
        """
        raise NotImplementedError(f"{type(self).__name__} implements neither run() nor arun()")

    async def arun(self, ctx: ToolContext, **kwargs: Any) -> Any:
        """Async execution entry point — the runtime always awaits this.

        The default implementation offloads :meth:`run` to a worker thread
        via :func:`asyncio.to_thread` (contextvars propagate; cancellation
        of the awaiting task is cooperative — the thread itself runs to
        completion, see the security docs on sync-tool timeouts).
        """
        return await asyncio_to_thread(self.run, ctx, **kwargs)
