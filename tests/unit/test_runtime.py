"""Runtime pipeline tests — the engineering-contract core.

These tests encode the execution contract from the build spec: happy paths,
unauthorized behavior, timeout/cancellation, stable invocation IDs, policy
before side effects, approvals, budgets, concurrency limits, and shutdown.
"""

from __future__ import annotations

import asyncio
import time

from ghemud_agentkit import (
    BudgetSet,
    Effect,
    InMemoryAuditSink,
    InMemoryEventCollector,
    InvocationMetadata,
    RetryPolicy,
    StaticProvider,
    ToolRegistry,
    ToolRuntime,
    tool,
)
from ghemud_agentkit.approvals import ApprovalManager
from ghemud_agentkit.events import EventType
from ghemud_agentkit.results import FailureKind

# ---------------------------------------------------------------------------
# Happy path (req 3)
# ---------------------------------------------------------------------------


async def test_happy_path_returns_content_and_audits(math_registry) -> None:
    audit = InMemoryAuditSink()
    runtime = ToolRuntime(math_registry, audit=audit)
    collector = InMemoryEventCollector(runtime.events)

    result = await runtime.run("add", {"a": 2, "b": 3})

    assert result.ok and result.content == 5
    assert result.attempts == 1
    assert result.duration is not None and result.duration >= 0
    # audit: one record, allowed + succeeded
    records = audit.records
    assert len(records) == 1
    assert records[0].policy_decision == "allow"
    assert records[0].result_status == "succeeded"
    assert records[0].invocation_id == result.invocation_id
    # lifecycle events in order under one invocation ID (req 8)
    types = [e.type for e in collector.for_invocation(result.invocation_id)]
    assert types == [
        EventType.INVOCATION_REQUESTED,
        EventType.INVOCATION_VALIDATED,
        EventType.INVOCATION_AUTHORIZED,
        EventType.INVOCATION_QUEUED,
        EventType.INVOCATION_RUNNING,
        EventType.INVOCATION_SUCCEEDED,
    ]


async def test_async_tool_execution(permissive_runtime) -> None:
    result = await permissive_runtime.run("mul", {"a": 6.0, "b": 7.0})
    assert result.ok and result.content == 42.0


async def test_sync_and_async_tools_both_supported(math_registry, audit_sink) -> None:
    runtime = ToolRuntime(math_registry, audit=audit_sink)
    sync_result = await runtime.run("add", {"a": 1, "b": 1})
    async_result = await runtime.run("mul", {"a": 2, "b": 2})
    assert sync_result.ok and async_result.ok


# ---------------------------------------------------------------------------
# Validation of untrusted input (reqs 2, 9)
# ---------------------------------------------------------------------------


async def test_malformed_arguments_rejected_before_execution(runtime) -> None:
    result = await runtime.run("add", {"a": "two"})
    assert not result.ok
    assert result.error.kind is FailureKind.VALIDATION
    # no execution events were emitted
    collector = runtime._test_collector
    assert not collector.of_type(EventType.INVOCATION_RUNNING)


async def test_oversized_arguments_rejected(runtime) -> None:
    from ghemud_agentkit.runtime import RuntimeConfig

    runtime.config = RuntimeConfig(
        argument_limits=type(runtime.config.argument_limits)(max_bytes=128)
    )
    result = await runtime.run("write_note", {"path": "x", "content": "z" * 10_000})
    assert result.error.kind is FailureKind.VALIDATION


async def test_extra_argument_fields_rejected(runtime) -> None:
    result = await runtime.run("add", {"a": 1, "b": 2, "extra": "inject"})
    assert result.error.kind is FailureKind.VALIDATION


# ---------------------------------------------------------------------------
# Policy evaluation before side effects (reqs 4, 10)
# ---------------------------------------------------------------------------


async def test_policy_denied_before_any_execution(runtime) -> None:
    executed = []
    # instrument: replace the shell tool's callable wrapper
    shell_tool = runtime.registry.get("shell")
    original = shell_tool.func
    shell_tool._func = lambda command: executed.append(command) or "ran"

    result = await runtime.run("shell", {"command": "rm -rf /"})

    assert result.error.kind is FailureKind.POLICY
    assert executed == []  # side effect never ran
    audit = runtime.audit_sink
    denial = [r for r in audit.records if r.result_status == "denied"]
    assert denial and denial[0].policy_decision == "deny"
    shell_tool._func = original  # restore


async def test_unknown_tool_is_not_found_error_not_exception(runtime) -> None:
    result = await runtime.run("does_not_exist", {})
    assert result.error.kind is FailureKind.NOT_FOUND


async def test_dry_run_previews_policy_without_executing(runtime) -> None:
    dry = runtime.dry_run("shell", {"command": "ls"})
    assert dry["decision"]["effect"] == Effect.DENY
    assert dry["valid"] is True
    assert not runtime._test_collector.of_type(EventType.INVOCATION_RUNNING)


# ---------------------------------------------------------------------------
# Approval flow (reqs 11, 12)
# ---------------------------------------------------------------------------


async def test_approval_required_medium_risk_tool(math_registry, audit_sink) -> None:
    approvals = ApprovalManager(StaticProvider(approved=True, decided_by="admin"))
    runtime = ToolRuntime(math_registry, audit=audit_sink, approvals=approvals)
    collector = InMemoryEventCollector(runtime.events)

    result = await runtime.run("write_note", {"path": "n.txt", "content": "hi"})

    assert result.ok
    events = [e.type for e in collector.events]
    assert EventType.APPROVAL_REQUESTED in events
    assert EventType.APPROVAL_GRANTED in events
    assert EventType.INVOCATION_SUCCEEDED in events


async def test_approval_denied_blocks_execution(math_registry, audit_sink) -> None:
    approvals = ApprovalManager(StaticProvider(approved=False, decided_by="admin"))
    runtime = ToolRuntime(math_registry, audit=audit_sink, approvals=approvals)

    result = await runtime.run("write_note", {"path": "n.txt", "content": "hi"})

    assert not result.ok
    assert result.error.kind is FailureKind.APPROVAL
    # audit records the denial
    assert any(r.result_status == "denied" for r in audit_sink.records)


async def test_expired_approval_decision_denies(math_registry, audit_sink) -> None:
    from ghemud_agentkit.approvals import ApprovalDecision

    class ExpiredProvider:
        async def decide(self, request):
            return ApprovalDecision(
                request_id=request.request_id,
                approved=True,
                decided_by="admin",
                decided_at=time.time() - 120.0,  # decided long ago
                decision_ttl=60.0,  # already expired
            )

    approvals = ApprovalManager(ExpiredProvider())
    runtime = ToolRuntime(math_registry, audit=audit_sink, approvals=approvals)

    result = await runtime.run("write_note", {"path": "n.txt", "content": "hi"})
    assert not result.ok
    assert result.error.kind is FailureKind.APPROVAL
    assert "expired" in result.error.message.lower()


# ---------------------------------------------------------------------------
# Timeouts and cancellation (req 6)
# ---------------------------------------------------------------------------


async def test_tool_timeout_enforced() -> None:
    registry = ToolRegistry()

    @tool(timeout=0.05)
    def sleepy(seconds: float) -> str:  # pragma: no cover - sleeps
        time.sleep(seconds)
        return "done"

    registry.register(sleepy)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())

    result = await runtime.run("sleepy", {"seconds": 5.0})
    assert not result.ok
    assert result.error.kind is FailureKind.TIMEOUT
    assert result.duration < 2.0  # did not wait for the sleep


async def test_cancellation_propagates() -> None:
    registry = ToolRegistry()

    @tool(timeout=10.0)
    async def hang(seconds: float) -> str:  # pragma: no cover - hangs
        await asyncio.sleep(seconds)
        return "done"

    registry.register(hang)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())

    task = asyncio.create_task(runtime.run("hang", {"seconds": 5.0}))
    await asyncio.sleep(0.05)
    task.cancel()
    result = await task  # pipeline resolves to a cancelled result
    assert result.error.kind is FailureKind.CANCELLED


# ---------------------------------------------------------------------------
# Retries (req 7)
# ---------------------------------------------------------------------------


async def test_retryable_tool_recovers_from_transient_failure() -> None:
    registry = ToolRegistry()
    attempts = {"n": 0}

    @tool(retryable=True, timeout=5.0)
    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectionError("db temporarily down")
        return "recovered"

    registry.register(flaky)
    runtime = ToolRuntime(
        registry,
        audit=InMemoryAuditSink(),
        config=None,
    )
    runtime.config.retry_policy = RetryPolicy(max_attempts=3, base_delay=0.01, jitter=False)

    result = await runtime.run("flaky", {})
    assert result.ok and result.content == "recovered"
    assert result.attempts == 3


async def test_non_retryable_tool_fails_fast() -> None:
    registry = ToolRegistry()
    attempts = {"n": 0}

    @tool()
    def broken() -> str:
        attempts["n"] += 1
        raise ConnectionError("no retry for me")

    registry.register(broken)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())
    runtime.config.retry_policy = RetryPolicy(max_attempts=3, base_delay=0.01)

    result = await runtime.run("broken", {})
    assert not result.ok
    assert attempts["n"] == 1  # never retried


async def test_application_error_not_retried_by_default() -> None:
    registry = ToolRegistry()
    attempts = {"n": 0}

    @tool(retryable=True, idempotent=True)
    def buggy() -> str:
        attempts["n"] += 1
        raise ValueError("app bug")

    registry.register(buggy)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())
    runtime.config.retry_policy = RetryPolicy(max_attempts=3, base_delay=0.01)

    result = await runtime.run("buggy", {})
    assert result.error.kind is FailureKind.APPLICATION
    assert attempts["n"] == 1  # application errors are not transient


# ---------------------------------------------------------------------------
# Budgets (req 13)
# ---------------------------------------------------------------------------


async def test_tool_call_budget_exhaustion_is_clean(math_registry) -> None:
    budgets = BudgetSet.create(tool_call_limit=1)
    runtime = ToolRuntime(math_registry, audit=InMemoryAuditSink(), budgets=budgets)

    first = await runtime.run("add", {"a": 1, "b": 1})
    assert first.ok
    second = await runtime.run("add", {"a": 2, "b": 2})
    assert not second.ok
    assert second.error.kind is FailureKind.BUDGET
    # budget state does not leak into the error message
    assert "reserved" not in second.error.message
    assert "consumed" not in second.error.message


# ---------------------------------------------------------------------------
# Concurrency (req 18)
# ---------------------------------------------------------------------------


async def test_concurrent_invocations_run_bounded() -> None:
    registry = ToolRegistry()
    peak = {"active": 0, "max": 0}
    lock = asyncio.Lock()

    @tool(timeout=5.0)
    async def work(i: int) -> int:  # pragma: no cover - workload
        async with lock:
            peak["active"] += 1
            peak["max"] = max(peak["max"], peak["active"])
        await asyncio.sleep(0.03)
        async with lock:
            peak["active"] -= 1
        return i

    registry.register(work)
    from ghemud_agentkit.runtime import RuntimeConfig

    runtime = ToolRuntime(
        registry,
        audit=InMemoryAuditSink(),
        config=RuntimeConfig(max_concurrent_global=2),
    )

    results = await asyncio.gather(*(runtime.run("work", {"i": i}) for i in range(8)))
    assert all(r.ok for r in results)
    assert peak["max"] <= 2


# ---------------------------------------------------------------------------
# Rate limits
# ---------------------------------------------------------------------------


async def test_rate_limit_rejects_burst_overload() -> None:
    registry = ToolRegistry()

    @tool(rate_limit=None)  # placeholder replaced below
    def ping() -> str:  # pragma: no cover - simple
        return "pong"

    # build tool with rate limit declaration
    from ghemud_agentkit.tools.base import RateLimit as RL

    @tool(rate_limit=RL(requests_per_minute=6000, burst=2))
    def limited_ping() -> str:
        return "pong"

    registry.register(limited_ping)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())

    first = await runtime.run("limited_ping", {})
    second = await runtime.run("limited_ping", {})
    third = await runtime.run("limited_ping", {})

    assert first.ok and second.ok
    assert not third.ok
    assert third.error.kind is FailureKind.RATE_LIMIT


# ---------------------------------------------------------------------------
# Shutdown (req 19)
# ---------------------------------------------------------------------------


async def test_shutdown_drains_and_reports() -> None:
    registry = ToolRegistry()

    @tool(timeout=5.0)
    async def slow() -> str:  # pragma: no cover - workload
        await asyncio.sleep(0.05)
        return "done"

    registry.register(slow)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())

    task = asyncio.create_task(runtime.run("slow", {}))
    await asyncio.sleep(0.01)
    report = await runtime.shutdown()
    result = await task
    assert result.ok
    assert report["in_flight_at_shutdown"] != {}
    assert report["still_running_after_drain"] == {}


async def test_runtime_rejects_work_after_shutdown(math_registry) -> None:
    runtime = ToolRuntime(math_registry, audit=InMemoryAuditSink())
    await runtime.shutdown()
    result = await runtime.run("add", {"a": 1, "b": 1})
    assert result.error.kind is FailureKind.INTERNAL


# ---------------------------------------------------------------------------
# Telemetry hygiene (req 5)
# ---------------------------------------------------------------------------


async def test_events_and_audit_never_contain_secrets() -> None:
    registry = ToolRegistry()

    @tool()
    def login(username: str, password: str) -> str:  # pragma: no cover - echo
        return f"welcome {username}"

    registry.register(login)
    audit = InMemoryAuditSink()
    runtime = ToolRuntime(registry, audit=audit)
    collector = InMemoryEventCollector(runtime.events)

    await runtime.run("login", {"username": "alice", "password": "hunter2"})

    dumped_events = str(collector.dump())
    assert "hunter2" not in dumped_events
    dumped_audit = str(audit.dump())
    assert "hunter2" not in dumped_audit


async def test_invocation_metadata_flows_to_audit(math_registry) -> None:
    audit = InMemoryAuditSink()
    runtime = ToolRuntime(math_registry, audit=audit)
    metadata = InvocationMetadata(actor_id="user-123", agent_id="agent-7")

    result = await runtime.run("add", {"a": 1, "b": 1}, metadata=metadata)
    record = audit.records[-1]
    assert record.actor_id == "user-123"
    assert record.agent_id == "agent-7"
    assert record.invocation_id == result.invocation_id
