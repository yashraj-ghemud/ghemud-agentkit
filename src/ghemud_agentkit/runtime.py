"""The ToolRuntime: the boundary between an agent decision and a side effect.

This is the module the mission statement is about. ``ToolRuntime.run`` is a
pipeline, in strict order:

1. **lookup** — the tool must exist (unknown → model-visible NOT_FOUND error);
2. **validate** — arguments are untrusted input, checked against the schema
   with size/depth limits *before anything else*;
3. **authorize** — the permission policy decides allow / deny / approval;
   denials happen here, before any side effect can begin (engineering
   requirement 10);
4. **approve** — approval-required invocations consult the approval manager,
   respecting request TTLs and decision TTLs;
5. **reserve** — rate limit token + concurrency slot + (if configured)
   budget reservation, all acquired before dispatch;
6. **execute** — timeout-bounded, retry-aware execution with the lifecycle
   tracker and event bus narrating every state change under one stable
   invocation ID;
7. **normalize** — the return value becomes a :class:`ToolResult`; failures
   become sanitized :class:`ErrorInfo` — never raw tracebacks;
8. **audit** — one tamper-evident audit record with the policy decision,
   redacted args digest, and outcome.

The pipeline is fail-closed: any exception at any stage resolves to an error
result with the correct failure kind. Runtime-internal invariant violations
surface as INTERNAL errors — visible, not swallowed.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ghemud_agentkit.approvals import ApprovalManager, AutoDenyProvider
from ghemud_agentkit.audit import AuditSink, InMemoryAuditSink
from ghemud_agentkit.budgets import BudgetSet
from ghemud_agentkit.concurrency import ConcurrencyLimiter, ExecutorPool, TokenBucketRateLimiter
from ghemud_agentkit.errors import (
    GhemudAgentKitError,
    LifecycleError,
    ToolNotFoundError,
    ToolTimeoutError,
)
from ghemud_agentkit.events import EventBus, EventType
from ghemud_agentkit.lifecycle import InvocationState, LifecycleTracker
from ghemud_agentkit.middleware import InvocationGate, MiddlewareChain
from ghemud_agentkit.permissions import (
    DefaultPolicy,
    Effect,
    PermissionPolicy,
    PermissionRequest,
    PolicyDecision,
)
from ghemud_agentkit.resilience import RetryController, RetryPolicy
from ghemud_agentkit.results import (
    ErrorInfo,
    FailureKind,
    StreamChunk,
    ToolResult,
    error_result,
    normalize_content,
    success_result,
)
from ghemud_agentkit.schema.redaction import redact_mapping
from ghemud_agentkit.schema.validation import ArgumentLimits, validate_arguments
from ghemud_agentkit.state import InMemoryStateStore, NamespacedStateView
from ghemud_agentkit.tools.base import CancellationHandle, Tool, ToolContext

__all__ = ["InvocationMetadata", "RuntimeConfig", "ToolRuntime"]


logger = logging.getLogger("ghemud_agentkit.runtime")

#: Sentinel pushed to stream queues when a streaming invocation is finished.
_STREAM_END = object()

#: Sentinel distinguishing "no audit argument given" (default: in-memory sink)
#: from an explicit ``audit=None`` (deliberate opt-out, warned).
_UNSET_AUDIT: Any = object()


class _RegistryLike(Protocol):
    def get(self, name: str) -> Tool: ...

    def has(self, name: str) -> bool: ...


def new_invocation_id() -> str:
    """Time-sortable unique invocation ID (UUIDv7-style, monotonic-friendly).

    Sortable IDs keep traces and audit logs naturally ordered by *when*, not
    by database insertion accident — which matters when you are reconstructing
    an incident timeline at 2 a.m.
    """
    timestamp_ms = int(time.time() * 1000)
    randomness = uuid.uuid4().hex[:12]
    return f"{timestamp_ms:012x}{randomness}"


async def _queue_backed_stream(
    source: AsyncIterator[Any], queue: asyncio.Queue[Any] | None
) -> AsyncIterator[Any]:
    """Forward an async iterator's items to the stream queue while yielding them."""
    async for item in source:
        if queue is not None:
            queue.put_nowait(item)
        yield item


@dataclass
class InvocationMetadata:
    """Who is asking, on whose behalf — attached to every invocation."""

    actor_id: str | None = None
    agent_id: str | None = None
    correlation_id: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class RuntimeConfig:
    """All runtime knobs, with safe defaults.

    Every default is chosen so that the *out-of-the-box* runtime is safe:
    bounded timeouts, bounded concurrency, conservative policy, auto-deny
    approvals.
    """

    default_timeout: float = 30.0
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    argument_limits: ArgumentLimits = field(default_factory=ArgumentLimits)
    max_concurrent_per_tool: int | None = 8
    max_concurrent_global: int | None = 32
    executor_workers: int = 16
    install_executor: bool = True
    approval_request_ttl: float = 300.0
    approval_decision_ttl: float = 60.0
    include_debug_events: bool = False
    shutdown_timeout: float = 30.0

    def __post_init__(self) -> None:
        if self.default_timeout <= 0:
            raise ValueError("default_timeout must be positive")
        if self.executor_workers < 1:
            raise ValueError("executor_workers must be >= 1")


class ToolRuntime:
    """Orchestrates the full invocation lifecycle.

    Parameters
    ----------
    registry:
        A :class:`ToolRegistry`, a :class:`CompositeToolRegistry`, or any
        object implementing ``get``/``has``.
    policy:
        Permission policy; defaults to :class:`DefaultPolicy` (safe/low
        allow, medium approval, high/critical deny).
    approvals:
        :class:`ApprovalManager`; defaults to auto-deny (safe for
        non-interactive environments).
    audit:
        :class:`AuditSink`. Defaults to an in-memory sink so every runtime
        audits out of the box. Passing ``audit=None`` explicitly disables
        auditing (a warning is logged — turning off the audit trail must be
        a decision, not an accident).
    events:
        :class:`EventBus`; a fresh one is created if omitted.
    budgets:
        Optional :class:`BudgetSet` the runtime reserves against per call.
    """

    def __init__(
        self,
        registry: _RegistryLike,
        *,
        policy: PermissionPolicy | None = None,
        approvals: ApprovalManager | None = None,
        events: EventBus | None = None,
        budgets: BudgetSet | None = None,
        config: RuntimeConfig | None = None,
        state: InMemoryStateStore | None = None,
        middleware: MiddlewareChain | None = None,
        audit: AuditSink | Any | None = _UNSET_AUDIT,
    ) -> None:
        self.registry = registry
        self.policy = policy or DefaultPolicy()
        self.events = events or EventBus()
        self.config = config or RuntimeConfig()
        self.budgets = budgets
        self._state = state or InMemoryStateStore()
        self._audit: AuditSink | None
        if audit is _UNSET_AUDIT:
            # Auditing on by default: in-memory, retention-bounded, verifiable.
            self._audit = InMemoryAuditSink()
        elif audit is None:
            self._audit = None
            logger.warning(
                "ToolRuntime created with audit=None; authorization decisions "
                "will not be recorded. This must be an explicit decision."
            )
        else:
            self._audit = audit
        self.approvals = approvals or ApprovalManager(
            AutoDenyProvider(),
            events=self.events,
            default_request_ttl=self.config.approval_request_ttl,
            default_decision_ttl=self.config.approval_decision_ttl,
        )
        if approvals is not None and getattr(approvals, "_events", None) is None:
            # Keep approval telemetry on the runtime's single event stream so
            # collectors see the whole invocation story in one place.
            approvals.attach_events(self.events)
        self._limiter = ConcurrencyLimiter(
            global_limit=self.config.max_concurrent_global,
            per_tool_limit=self.config.max_concurrent_per_tool,
        )
        self.middleware = middleware or MiddlewareChain()
        self._pool = ExecutorPool(max_workers=self.config.executor_workers)
        self._rate_limiters: dict[str, TokenBucketRateLimiter] = {}
        self._rate_lock = threading.Lock()
        self._active: dict[str, tuple[LifecycleTracker, CancellationHandle]] = {}
        self._active_lock = threading.Lock()
        self._closed = False
        self._executor_installed = False

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------

    @property
    def audit_sink(self) -> AuditSink | None:
        return self._audit

    def _rate_limiter_for(self, tool: Tool) -> TokenBucketRateLimiter | None:
        declaration = tool.spec.rate_limit
        if declaration is None:
            return None
        with self._rate_lock:
            limiter = self._rate_limiters.get(tool.spec.name)
            if limiter is None:
                limiter = TokenBucketRateLimiter(
                    requests_per_minute=declaration.requests_per_minute,
                    burst=declaration.burst,
                )
                self._rate_limiters[tool.spec.name] = limiter
            return limiter

    def active_invocations(self) -> dict[str, str]:
        """Invocation IDs currently in flight, mapped to their state."""
        with self._active_lock:
            return {iid: tracker.state.value for iid, (tracker, _) in self._active.items()}

    # ------------------------------------------------------------------
    # Dry run: validation + policy without execution
    # ------------------------------------------------------------------

    def dry_run(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        metadata: InvocationMetadata | None = None,
    ) -> dict[str, Any]:
        """Validate and authorize *without executing* — the policy preview.

        Used by ``ghemud-agentkit run --dry-run`` and by cautious agents that check
        before committing. Never emits RUNNING events and never audits an
        execution record (it does emit the policy-decision event).
        """
        metadata = metadata or InvocationMetadata()
        try:
            tool = self.registry.get(name)
        except ToolNotFoundError as exc:
            return {
                "tool": name,
                "valid": False,
                "decision": None,
                "error": ErrorInfo.from_exception(exc, kind=FailureKind.NOT_FOUND).as_dict(),
            }

        try:
            validated = validate_arguments(
                tool.spec.args_schema, arguments, limits=self.config.argument_limits
            )
            valid = True
            validation_errors: list[dict[str, str]] = []
        except GhemudAgentKitError as exc:
            validated, valid = {}, False
            validation_errors = getattr(exc, "errors", []) or [{"path": "$", "message": str(exc)}]

        decision = None
        if valid:
            request = self._permission_request(tool, validated, metadata, invocation_id=None)
            decision = self.policy.evaluate(request).as_dict()

        return {
            "tool": name,
            "valid": valid,
            "validation_errors": validation_errors,
            "decision": decision,
            "side_effects": tool.spec.side_effects.as_dict(),
            "risk_level": str(tool.spec.summary()["risk_level"]),
        }

    # ------------------------------------------------------------------
    # The pipeline
    # ------------------------------------------------------------------

    async def run(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        metadata: InvocationMetadata | None = None,
        _stream_queue: asyncio.Queue[Any] | None = None,
    ) -> ToolResult:
        """Execute one tool invocation through the full pipeline.

        ``_stream_queue`` is internal: when supplied (by :meth:`run_stream`),
        streaming tool output is forwarded to the queue as it is produced.
        """
        if self._closed:
            return self._internal_error_result(
                None, name, RuntimeError("runtime is shut down"), FailureKind.INTERNAL
            )
        metadata = metadata or InvocationMetadata()
        invocation_id = new_invocation_id()
        tracker = LifecycleTracker(invocation_id=invocation_id)
        cancellation = CancellationHandle()
        with self._active_lock:
            self._active[invocation_id] = (tracker, cancellation)

        self.events.emit(
            EventType.INVOCATION_REQUESTED,
            invocation_id=invocation_id,
            data={"tool": name, "actor_id": metadata.actor_id, "agent_id": metadata.agent_id},
        )
        started = time.monotonic()
        try:
            result = await self._run_pipeline(
                invocation_id,
                name,
                arguments or {},
                metadata,
                tracker,
                cancellation,
                started,
                stream_queue=_stream_queue,
            )
        except asyncio.CancelledError:
            result = await self._finalize_cancelled(
                invocation_id, name, tracker, started, args=arguments or {}
            )
        except BaseException as exc:
            result = self._internal_error_result(invocation_id, name, exc, FailureKind.INTERNAL)
        else:
            # Middleware after-hooks (onion unwrap) — applied to every
            # terminal result, including policy denials.
            if len(self.middleware) and result.tool_name is not None:
                gate = InvocationGate(
                    invocation_id=invocation_id,
                    tool_name=result.tool_name,
                    arguments=redact_mapping(arguments or {}),
                    capabilities=frozenset(self._capabilities_for(result.tool_name)),
                    actor_id=metadata.actor_id,
                    agent_id=metadata.agent_id,
                )
                result = self.middleware.run_after(gate, result)
        finally:
            with self._active_lock:
                self._active.pop(invocation_id, None)
            if _stream_queue is not None:
                _stream_queue.put_nowait(_STREAM_END)
        return result

    async def _run_pipeline(
        self,
        invocation_id: str,
        name: str,
        arguments: Mapping[str, Any],
        metadata: InvocationMetadata,
        tracker: LifecycleTracker,
        cancellation: CancellationHandle,
        started: float,
        *,
        stream_queue: asyncio.Queue[Any] | None = None,
    ) -> ToolResult:
        # 1. lookup -------------------------------------------------------
        try:
            tool = self.registry.get(name)
        except ToolNotFoundError as exc:
            return self._error_result(
                invocation_id,
                name,
                tracker,
                exc,
                FailureKind.NOT_FOUND,
                started,
                arguments,
                "unknown-tool",
            )

        # 2. validate -----------------------------------------------------
        try:
            validated = validate_arguments(
                tool.spec.args_schema, arguments, limits=self.config.argument_limits
            )
        except GhemudAgentKitError as exc:
            return self._error_result(
                invocation_id,
                name,
                tracker,
                exc,
                FailureKind.VALIDATION,
                started,
                arguments,
                "schema-validation",
            )
        tracker.transition(InvocationState.VALIDATED)
        self.events.emit(
            EventType.INVOCATION_VALIDATED,
            invocation_id=invocation_id,
            data={"tool": name},
        )

        # 3. authorize ----------------------------------------------------
        request = self._permission_request(tool, validated, metadata, invocation_id)
        decision = self.policy.evaluate(request)
        if decision.denied:
            self.events.emit(
                EventType.INVOCATION_DENIED,
                invocation_id=invocation_id,
                data={"tool": name, "reason": decision.reason, "rule": decision.matched_rule},
            )
            tracker.transition(InvocationState.DENIED, detail=decision.reason)
            self._audit_record(
                invocation_id,
                name,
                decision,
                arguments,
                "denied",
                metadata,
                error_class="PolicyDeniedError",
            )
            from ghemud_agentkit.errors import PolicyDeniedError

            return self._error_result(
                invocation_id,
                name,
                tracker,
                PolicyDeniedError(
                    f"policy denied {name!r}: {decision.reason}",
                    capabilities=sorted(request.capabilities),
                ),
                FailureKind.POLICY,
                started,
                arguments,
                "policy",
            )

        # 4. middleware before-hooks (may adjust args or veto) ------------
        # Runs BEFORE the approval gate so a human approves the arguments
        # that will actually execute (adjusted), and a veto avoids bothering
        # the human at all. State is still VALIDATED here, so a middleware
        # denial takes the validated->denied edge.
        if len(self.middleware):
            gate = InvocationGate(
                invocation_id=invocation_id,
                tool_name=name,
                arguments=redact_mapping(validated, secret_fields=set(tool.spec.secret_fields)),
                capabilities=frozenset(tool.spec.capabilities),
                actor_id=metadata.actor_id,
                agent_id=metadata.agent_id,
            )
            try:
                adjusted = self.middleware.run_before(gate)
            except GhemudAgentKitError as exc:
                # A middleware veto lands in the same audit + denial flow as
                # a policy denial (tenant quotas, extra guardrails, ...).
                tracker.transition(InvocationState.DENIED, detail=exc.message)
                self._audit_record(
                    invocation_id,
                    name,
                    decision,
                    arguments,
                    "denied",
                    metadata,
                    error_class=exc.__class__.__name__,
                )
                return self._error_result(
                    invocation_id,
                    name,
                    tracker,
                    exc,
                    FailureKind.POLICY,
                    started,
                    arguments,
                    "middleware",
                )
            if adjusted is not None and dict(adjusted) != dict(validated):
                # Middleware-adjusted arguments are RE-VALIDATED: the
                # invariant "tools only ever receive schema-valid arguments"
                # is the runtime's core promise and applies to trusted code
                # too. A middleware that wants to adjust arguments must stay
                # within the schema.
                validated = validate_arguments(
                    tool.spec.args_schema, adjusted, limits=self.config.argument_limits
                )

        # 5. approval gate --------------------------------------------------
        if decision.requires_approval:
            tracker.transition(InvocationState.AWAITING_APPROVAL, detail=decision.reason)
            approval_request = self.approvals.create_request(
                tool_name=name,
                arguments=redact_mapping(validated, secret_fields=set(tool.spec.secret_fields)),
                capabilities=frozenset(tool.spec.capabilities),
                decision=decision,
                risk_level=tool.spec.risk_level,
                invocation_id=invocation_id,
                actor_id=metadata.actor_id,
                agent_id=metadata.agent_id,
            )
            approval_decision = await self.approvals.resolve(approval_request)
            try:
                self.approvals.validate_decision(approval_decision)
            except GhemudAgentKitError as exc:
                tracker.transition(InvocationState.DENIED, detail=exc.message)
                self._audit_record(
                    invocation_id,
                    name,
                    decision,
                    arguments,
                    "denied",
                    metadata,
                    error_class=exc.__class__.__name__,
                )
                return self._error_result(
                    invocation_id,
                    name,
                    tracker,
                    exc,
                    FailureKind.APPROVAL,
                    started,
                    arguments,
                    "approval",
                )

        tracker.transition(InvocationState.AUTHORIZED, detail=decision.matched_rule or "allow")
        self.events.emit(
            EventType.INVOCATION_AUTHORIZED,
            invocation_id=invocation_id,
            data={"tool": name, "rule": decision.matched_rule},
        )

        # 6. execute (with rate limit, concurrency, budget, retries) ------
        return await self._execute(
            invocation_id,
            tool,
            validated,
            arguments,
            metadata,
            tracker,
            cancellation,
            started,
            stream_queue=stream_queue,
        )

    # ------------------------------------------------------------------
    # Execution stage
    # ------------------------------------------------------------------

    async def _execute(
        self,
        invocation_id: str,
        tool: Tool,
        validated: dict[str, Any],
        raw_arguments: Mapping[str, Any],
        metadata: InvocationMetadata,
        tracker: LifecycleTracker,
        cancellation: CancellationHandle,
        started: float,
        *,
        retry_controller: RetryController | None = None,
        stream_queue: asyncio.Queue[Any] | None = None,
    ) -> ToolResult:
        """Dispatch one execution attempt (rate limit, slots, budget, timeout).

        Retries re-enter this method through :meth:`_handle_failure`; the
        lifecycle tracker follows RUNNING -> QUEUED -> RUNNING per attempt so
        every attempt is visible in the transition history.
        """
        name = tool.spec.name
        timeout = (
            tool.spec.timeout if tool.spec.timeout is not None else self.config.default_timeout
        )
        deadline = time.monotonic() + timeout if timeout is not None else None
        controller = retry_controller or RetryController(
            self.config.retry_policy,
            tool_retryable=tool.spec.retryable,
            deadline=deadline,
        )
        attempt = controller.on_attempt_started()
        rate_limiter = self._rate_limiter_for(tool)
        ctx = self._build_context(invocation_id, tool, tracker, cancellation, deadline, metadata)

        budget_reserved = False
        lease = None
        dispatched = False
        try:
            if self.budgets is not None:
                self.budgets.reserve_tool_call()
                budget_reserved = True

            if rate_limiter is not None:
                # Fails fast (retryable) without dispatching — a rate-limited
                # call must never start, so no partial side effects occur.
                rate_limiter.acquire_or_raise()

            lease = await self._limiter.acquire(name)
            tracker.transition(
                InvocationState.QUEUED,
                detail=f"attempt {attempt}" if attempt > 1 else None,
            )
            self.events.emit(
                EventType.INVOCATION_QUEUED, invocation_id=invocation_id, data={"tool": name}
            )

            self._pool.track(invocation_id, name)
            dispatched = True
            tracker.transition(InvocationState.RUNNING)
            self.events.emit(
                EventType.INVOCATION_RUNNING,
                invocation_id=invocation_id,
                data={"tool": name, "attempt": attempt},
            )

            self._maybe_install_executor()
            outcome: Any
            try:
                # timeout is always set: spec.timeout or the runtime default
                outcome = await asyncio.wait_for(tool.arun(ctx, **validated), timeout=timeout)
            except TimeoutError as exc:
                raise ToolTimeoutError(f"tool {name!r} exceeded timeout of {timeout}s") from exc

            # Streaming extension: async-iterator outcomes are consumed
            # chunk-by-chunk (forwarded to the stream queue when streaming)
            # and aggregated into the terminal result — non-streaming
            # consumers see a normal ToolResult and never know.
            if hasattr(outcome, "__aiter__"):
                collected: list[Any] = []
                async for item in _queue_backed_stream(outcome, stream_queue):
                    collected.append(item)
                outcome = collected[0] if len(collected) == 1 else collected

            duration = time.monotonic() - started
            content = normalize_content(outcome)
            tracker.transition(InvocationState.SUCCEEDED)
            self.events.emit(
                EventType.INVOCATION_SUCCEEDED,
                invocation_id=invocation_id,
                data={"tool": name, "duration": round(duration, 6), "attempt": attempt},
            )
            if self.budgets is not None:
                # Commit actuals: one tool call, measured duration.
                self.budgets.commit_tool_call(duration=duration)
                budget_reserved = False
            self._audit_record(
                invocation_id,
                name,
                PolicyDecision(Effect.ALLOW, "executed", "runtime"),
                raw_arguments,
                "succeeded",
                metadata,
                duration=duration,
                attempts=attempt,
            )
            return success_result(
                content,
                invocation_id=invocation_id,
                tool_name=name,
                duration=duration,
                attempts=attempt,
                metadata={"capabilities": sorted(tool.spec.capabilities)},
            )

        except asyncio.CancelledError:
            if self.budgets is not None and budget_reserved:
                self.budgets.release_tool_call()
            raise
        except BaseException as exc:
            return await self._handle_failure(
                invocation_id=invocation_id,
                tool=tool,
                validated=validated,
                raw_arguments=raw_arguments,
                metadata=metadata,
                tracker=tracker,
                cancellation=cancellation,
                started=started,
                exc=exc,
                controller=controller,
                attempt=attempt,
                budget_reserved=budget_reserved,
                dispatched=dispatched,
            )
        finally:
            if lease is not None:
                lease.release()
            if dispatched:
                self._pool.untrack(invocation_id)

    async def _handle_failure(
        self,
        *,
        invocation_id: str,
        tool: Tool,
        validated: dict[str, Any],
        raw_arguments: Mapping[str, Any],
        metadata: InvocationMetadata,
        tracker: LifecycleTracker,
        cancellation: CancellationHandle,
        started: float,
        exc: BaseException,
        controller: RetryController,
        attempt: int,
        budget_reserved: bool,
        dispatched: bool,
    ) -> ToolResult:
        """Classify a failure; retry or finalize. Never raises."""
        from ghemud_agentkit.resilience import classify_exception

        name = tool.spec.name
        kind = classify_exception(exc)
        if isinstance(exc, GhemudAgentKitError) and kind is FailureKind.INTERNAL:
            # GhemudAgentKitError that is not one of the classified subclasses is an
            # internal-invariant class failure; surface it as such.
            kind = FailureKind.INTERNAL
        if isinstance(exc, ToolTimeoutError):
            kind = FailureKind.TIMEOUT

        outcome = controller.on_failure(exc)
        if outcome.should_retry:
            self.events.emit(
                EventType.RETRY_SCHEDULED,
                invocation_id=invocation_id,
                data={
                    "tool": name,
                    "attempt": attempt,
                    "delay": round(outcome.delay, 4),
                    "kind": kind.value,
                },
            )
            if self.budgets is not None and budget_reserved:
                self.budgets.release_tool_call()
            await asyncio.sleep(outcome.delay)
            return await self._execute(
                invocation_id,
                tool,
                validated,
                raw_arguments,
                metadata,
                tracker,
                cancellation,
                started,
                retry_controller=controller,
            )

        # Terminal failure: settle budget (dispatched work happened -> commit;
        # pre-dispatch failure -> release), transition, emit, audit, return.
        if self.budgets is not None and budget_reserved:
            if dispatched:
                self.budgets.commit_tool_call(duration=time.monotonic() - started)
            else:
                self.budgets.release_tool_call()
        duration = time.monotonic() - started
        target_state = (
            InvocationState.TIMED_OUT if kind is FailureKind.TIMEOUT else InvocationState.FAILED
        )
        try:
            tracker.transition(target_state, detail=str(exc)[:200])
        except LifecycleError:  # already terminal (e.g. cancellation race)
            pass
        event_type = (
            EventType.INVOCATION_TIMED_OUT
            if kind is FailureKind.TIMEOUT
            else EventType.INVOCATION_FAILED
        )
        self.events.emit(
            event_type,
            invocation_id=invocation_id,
            data={
                "tool": name,
                "kind": kind.value,
                "attempt": attempt,
                "duration": round(duration, 6),
                **({"error": str(exc)[:200]} if self.config.include_debug_events else {}),
            },
        )
        self._audit_record(
            invocation_id,
            name,
            PolicyDecision(Effect.ALLOW, "executed", "runtime"),
            raw_arguments,
            "failed",
            metadata,
            error_class=exc.__class__.__name__,
            duration=duration,
            attempts=attempt,
        )
        return error_result(
            ErrorInfo.from_exception(
                exc, kind=kind, include_detail=self.config.include_debug_events
            ),
            invocation_id=invocation_id,
            tool_name=name,
            duration=duration,
            attempts=attempt,
        )

    # Cancellation / shutdown
    # ------------------------------------------------------------------

    async def _finalize_cancelled(
        self,
        invocation_id: str,
        name: str | None,
        tracker: LifecycleTracker,
        started: float,
        *,
        args: Mapping[str, Any],
        metadata: InvocationMetadata | None = None,
    ) -> ToolResult:
        duration = time.monotonic() - started
        if not tracker.is_terminal:
            try:
                tracker.transition(InvocationState.CANCELLED)
            except LifecycleError:  # pragma: no cover - race with terminal state
                pass
        self.events.emit(
            EventType.INVOCATION_CANCELLED,
            invocation_id=invocation_id,
            data={"tool": name, "duration": round(duration, 6)},
        )
        return error_result(
            ErrorInfo(kind=FailureKind.CANCELLED, message="invocation cancelled"),
            invocation_id=invocation_id,
            tool_name=name,
            duration=duration,
        )

    def cancel(self, invocation_id: str) -> bool:
        """Request cooperative cancellation of an in-flight invocation."""
        with self._active_lock:
            entry = self._active.get(invocation_id)
        if entry is None:
            return False
        _tracker, handle = entry
        handle.cancel()
        return True

    async def shutdown(self) -> dict[str, Any]:
        """Drain in-flight work and release resources (async-friendly).

        Cancellation is requested for every in-flight invocation, then the
        runtime *yields to the event loop* while polling — a blocking drain
        would starve the async tools it is waiting for. Returns a report:
        in-flight invocations at shutdown start, what remained after the
        drain window, and pool stats. Shutdown never silently abandons work
        — whatever is still running is reported by name (engineering
        requirement 19).
        """
        self._closed = True
        with self._active_lock:
            active_snapshot = dict(self._active)
        report: dict[str, Any] = {
            "in_flight_at_shutdown": {
                iid: tracker.state.value for iid, (tracker, _) in active_snapshot.items()
            },
        }
        # Request cooperative cancellation so well-behaved tools exit early.
        for _, (_, handle) in active_snapshot.items():
            handle.cancel()
        # Stop accepting new queued work, then poll without blocking the loop.
        self._pool.begin_shutdown()
        deadline = time.monotonic() + self.config.shutdown_timeout
        while time.monotonic() < deadline:
            with self._active_lock:
                still_active = len(self._active)
            if still_active == 0 and not self._pool.in_flight():
                break
            await asyncio.sleep(0.01)
        remaining = self._pool.in_flight()
        report["still_running_after_drain"] = remaining
        report["active_invocations_after_drain"] = self.active_invocations()
        self.events.emit(
            EventType.RUNTIME_SHUTDOWN,
            data={"in_flight": len(active_snapshot), "remaining": len(remaining)},
        )
        return report

    # ------------------------------------------------------------------
    # Sync facade
    # ------------------------------------------------------------------

    def run_sync(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        metadata: InvocationMetadata | None = None,
    ) -> ToolResult:
        """Synchronous facade over :meth:`run`.

        Spawns a private event loop; calling it from inside a running loop
        raises ``RuntimeError`` (use ``await run`` there). The executor is
        installed per-call and drained afterwards, so repeated ``run_sync``
        calls in one process do not leak threads.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "run_sync() cannot be called from a running event loop; "
                "use `await runtime.run(...)`"
            )
        return asyncio.run(self._run_isolated(name, arguments, metadata))

    async def _run_isolated(
        self,
        name: str,
        arguments: Mapping[str, Any] | None,
        metadata: InvocationMetadata | None,
    ) -> ToolResult:
        self._maybe_install_executor()
        return await self.run(name, arguments, metadata=metadata)

    async def run_stream(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        metadata: InvocationMetadata | None = None,
    ) -> AsyncIterator[StreamChunk | ToolResult]:
        """Stream a tool invocation: yield chunks, then the terminal result.

        Yields :class:`ghemud_agentkit.results.StreamChunk` items as the tool
        produces them (for tools returning async iterators) and finally the
        :class:`ToolResult`. Non-streaming tools simply yield the result.
        All pipeline stages (validation, policy, audit) apply unchanged —
        streaming is a presentation concern, not a policy bypass.
        """
        queue: asyncio.Queue[Any] = asyncio.Queue()
        task = asyncio.create_task(
            self.run(name, arguments, metadata=metadata, _stream_queue=queue)
        )
        while True:
            item = await queue.get()
            if item is _STREAM_END:
                break
            yield item
        result = await task
        yield result

    def _capabilities_for(self, tool_name: str) -> list[str]:
        try:
            tool = self.registry.get(tool_name)
        except ToolNotFoundError:
            return []
        return sorted(tool.spec.capabilities)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _maybe_install_executor(self) -> None:
        """Install the bounded pool as this loop's default executor (once).

        Sync tools offload via :func:`asyncio.to_thread`, which uses the
        loop's default executor. If the application already installed its
        own default executor, Ghemud AgentKit respects it (and logs once) — our
        shutdown drain then does not cover those threads, which the docs
        state plainly.
        """
        if not self.config.install_executor:
            return
        if self._executor_installed:
            return
        loop = asyncio.get_running_loop()
        current = getattr(loop, "_default_executor", None)
        if current is None:
            loop.set_default_executor(self._pool._executor)
            self._executor_installed = True
        else:
            logger.info(
                "event loop already has a default executor; Ghemud AgentKit will use it "
                "for sync tools and cannot drain it on shutdown"
            )
            self._executor_installed = True

    def _permission_request(
        self,
        tool: Tool,
        validated_arguments: Mapping[str, Any],
        metadata: InvocationMetadata,
        invocation_id: str | None,
    ) -> PermissionRequest:
        spec = tool.spec
        return PermissionRequest(
            tool_name=spec.name,
            capabilities=frozenset(spec.capabilities),
            arguments=redact_mapping(validated_arguments, secret_fields=set(spec.secret_fields)),
            risk_level=spec.risk_level,
            tags=frozenset(spec.tags),
            actor_id=metadata.actor_id,
            agent_id=metadata.agent_id,
            invocation_id=invocation_id,
            side_effects=spec.side_effects.as_dict(),
        )

    def _build_context(
        self,
        invocation_id: str,
        tool: Tool,
        tracker: LifecycleTracker,
        cancellation: CancellationHandle,
        deadline: float | None,
        metadata: InvocationMetadata,
    ) -> ToolContext:
        timeout = (
            tool.spec.timeout if tool.spec.timeout is not None else self.config.default_timeout
        )
        effective_deadline = deadline
        if effective_deadline is None and timeout is not None:
            effective_deadline = time.monotonic() + timeout
        return ToolContext(
            invocation_id=invocation_id,
            tool_name=tool.spec.name,
            attempt=tracker.history().count(lambda t: t.to_state is InvocationState.RUNNING) + 1,
            deadline=effective_deadline,
            cancellation=cancellation,
            state=NamespacedStateView(self._state, invocation_id),
            metadata={
                "actor_id": metadata.actor_id,
                "agent_id": metadata.agent_id,
                "correlation_id": metadata.correlation_id,
                **dict(metadata.extra),
            },
            logger=logging.getLogger(f"ghemud_agentkit.tool.{tool.spec.name}"),
        )

    def _error_result(
        self,
        invocation_id: str,
        name: str,
        tracker: LifecycleTracker,
        exc: BaseException,
        kind: FailureKind,
        started: float,
        raw_arguments: Mapping[str, Any],
        stage: str,
    ) -> ToolResult:
        duration = time.monotonic() - started
        state_map = {
            FailureKind.VALIDATION: None,  # stays REQUESTED
            FailureKind.NOT_FOUND: None,
            FailureKind.POLICY: InvocationState.DENIED,
            FailureKind.APPROVAL: InvocationState.DENIED,
        }
        target = state_map.get(kind)
        if target is not None and not tracker.is_terminal:
            try:
                tracker.transition(target, detail=str(exc)[:200])
            except LifecycleError:  # pragma: no cover
                pass
        event_type = (
            EventType.INVOCATION_DENIED
            if kind in (FailureKind.POLICY, FailureKind.APPROVAL)
            else EventType.INVOCATION_FAILED
        )
        self.events.emit(
            event_type,
            invocation_id=invocation_id,
            data={"tool": name, "kind": kind.value, "stage": stage},
        )
        return error_result(
            ErrorInfo.from_exception(exc, kind=kind, include_detail=True),
            invocation_id=invocation_id,
            tool_name=name,
            duration=duration,
        )

    def _internal_error_result(
        self,
        invocation_id: str | None,
        name: str | None,
        exc: BaseException,
        kind: FailureKind,
    ) -> ToolResult:
        self.events.emit(
            EventType.INTERNAL_ERROR,
            invocation_id=invocation_id,
            data={"tool": name, "error": exc.__class__.__name__},
        )
        logger.exception("internal runtime error in invocation %s", invocation_id)
        return error_result(
            ErrorInfo.from_exception(exc, kind=kind),
            invocation_id=invocation_id,
            tool_name=name,
        )

    def _audit_record(
        self,
        invocation_id: str,
        tool_name: str,
        decision: PolicyDecision,
        arguments: Mapping[str, Any],
        result_status: str,
        metadata: InvocationMetadata,
        **extra: Any,
    ) -> None:
        if self._audit is None:
            return
        record_method = getattr(self._audit, "record", None)
        if record_method is not None:
            record_method(
                invocation_id=invocation_id,
                tool=tool_name,
                policy_decision=decision.effect,
                arguments=arguments,
                result_status=result_status,
                actor_id=metadata.actor_id,
                agent_id=metadata.agent_id,
                **extra,
            )
        else:  # pragma: no cover - custom sinks without record()
            from ghemud_agentkit.audit import compute_args_digest

            self._audit.append(
                self._audit.build(  # type: ignore[attr-defined]
                    invocation_id=invocation_id,
                    tool=tool_name,
                    policy_decision=decision.effect,
                    args_digest=compute_args_digest(redact_mapping(arguments)),
                    result_status=result_status,
                    actor_id=metadata.actor_id,
                    agent_id=metadata.agent_id,
                    **extra,
                )
            )
