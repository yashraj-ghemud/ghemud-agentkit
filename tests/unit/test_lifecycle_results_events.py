"""Lifecycle, results, events, permissions, approvals unit tests."""

from __future__ import annotations

import asyncio

import pytest

from ghemud_agentkit.approvals import (
    ApprovalDecision,
    ApprovalManager,
    ApprovalRequest,
    AutoDenyProvider,
    CallbackProvider,
    StaticProvider,
)
from ghemud_agentkit.audit import InMemoryAuditSink, compute_args_digest
from ghemud_agentkit.budgets import Budget, BudgetSet
from ghemud_agentkit.errors import BudgetExceededError, LifecycleError
from ghemud_agentkit.events import EventBus, EventType, InMemoryEventCollector
from ghemud_agentkit.lifecycle import InvocationState, LifecycleTracker
from ghemud_agentkit.permissions import (
    ChainedPolicy,
    DefaultPolicy,
    Effect,
    PermissionRequest,
    PolicyDecision,
    PolicyRule,
    RuleBasedPolicy,
    policy_from_dict,
)
from ghemud_agentkit.results import (
    ErrorInfo,
    FailureKind,
    ResultStatus,
    ToolResult,
    normalize_content,
    success_result,
)
from ghemud_agentkit.tools.base import RiskLevel

# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


def _tracker() -> LifecycleTracker:
    return LifecycleTracker(invocation_id="test-inv")


def test_happy_path_transitions() -> None:
    tracker = _tracker()
    tracker.transition(InvocationState.VALIDATED)
    tracker.transition(InvocationState.AUTHORIZED)
    tracker.transition(InvocationState.QUEUED)
    tracker.transition(InvocationState.RUNNING)
    tracker.transition(InvocationState.SUCCEEDED)
    assert tracker.is_terminal
    assert [t.to_state for t in tracker.history()] == [
        InvocationState.VALIDATED,
        InvocationState.AUTHORIZED,
        InvocationState.QUEUED,
        InvocationState.RUNNING,
        InvocationState.SUCCEEDED,
    ]


def test_illegal_transition_raises() -> None:
    tracker = _tracker()
    with pytest.raises(LifecycleError):
        tracker.transition(InvocationState.RUNNING)  # requested -> running is illegal


def test_terminal_state_is_frozen() -> None:
    tracker = _tracker()
    tracker.transition(InvocationState.VALIDATED)
    tracker.transition(InvocationState.DENIED)
    with pytest.raises(LifecycleError, match="terminal"):
        tracker.transition(InvocationState.VALIDATED)


def test_cancellation_from_any_active_state() -> None:
    for prepare in (
        lambda t: None,
        lambda t: t.transition(InvocationState.VALIDATED),
        lambda t: (
            t.transition(InvocationState.VALIDATED),
            t.transition(InvocationState.AUTHORIZED),
        ),
    ):
        tracker = _tracker()
        prepare(tracker)
        tracker.transition(InvocationState.CANCELLED)
        assert tracker.state is InvocationState.CANCELLED


def test_retry_loop_transition_running_to_queued() -> None:
    tracker = _tracker()
    tracker.transition(InvocationState.VALIDATED)
    tracker.transition(InvocationState.AUTHORIZED)
    tracker.transition(InvocationState.QUEUED)
    tracker.transition(InvocationState.RUNNING)
    tracker.transition(InvocationState.QUEUED, detail="retry")
    tracker.transition(InvocationState.RUNNING)
    tracker.transition(InvocationState.SUCCEEDED)


def test_listener_callback_receives_transitions() -> None:
    tracker = _tracker()
    seen: list[str] = []
    tracker.on_transition(lambda iid, t: seen.append(t.to_state.value))
    tracker.transition(InvocationState.VALIDATED)
    assert seen == ["validated"]


def test_failing_listener_does_not_break_transitions() -> None:
    tracker = _tracker()

    def bad(_iid, _t):
        raise RuntimeError("listener bug")

    tracker.on_transition(bad)
    tracker.transition(InvocationState.VALIDATED)  # must not raise
    assert tracker.state is InvocationState.VALIDATED


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def test_success_result_projection_is_model_safe() -> None:
    result = success_result({"answer": 42}, tool_name="add", invocation_id="i1")
    projection = result.for_model()
    assert projection["content"] == {"answer": 42}
    assert "metadata" not in projection


def test_error_result_hides_traceback() -> None:
    error = ErrorInfo.from_exception(
        ValueError("boom at /etc/passwd"), kind=FailureKind.APPLICATION
    )
    result = ToolResult(status=ResultStatus.ERROR, error=error)
    projection = result.for_model()
    assert "boom at /etc/passwd" in projection["error"]["message"]  # message kept
    assert "traceback" not in str(projection).lower()
    assert result.ok is False


def test_error_info_redacts_secret_shapes() -> None:
    error = ErrorInfo.from_exception(
        RuntimeError("failed with token sk-abcdefghijklmnopqrst"),
        kind=FailureKind.APPLICATION,
    )
    assert "sk-abcdefghijklmnopqrst" not in error.message


def test_normalize_content_conversions() -> None:
    import datetime
    import uuid
    from enum import Enum

    class Color(Enum):
        RED = "red"

    assert normalize_content(Color.RED) == "red"
    assert normalize_content(datetime.datetime(2024, 1, 1)) == "2024-01-01T00:00:00"
    assert normalize_content(uuid.UUID(int=7)) == str(uuid.UUID(int=7))
    assert normalize_content({"b": 2, "a": {1: "x"}}) == {"b": 2, "a": {"1": "x"}}
    assert normalize_content(b"bytes") == "bytes"
    with pytest.raises(TypeError):
        normalize_content(object())


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


def test_event_bus_fan_out_and_isolation() -> None:
    bus = EventBus()
    collected: list[str] = []
    bus.subscribe(lambda e: collected.append(e.type.value))
    bus.subscribe(lambda e: (_ for _ in ()).throw(RuntimeError("bad subscriber")))
    event = bus.emit(EventType.INVOCATION_REQUESTED, invocation_id="i1", data={"tool": "t"})
    assert collected == ["invocation.requested"]
    assert event.invocation_id == "i1"
    assert event.sequence == 1


def test_event_data_redacted_at_emission() -> None:
    bus = EventBus()
    seen: dict = {}
    bus.subscribe(lambda e: seen.update(e.data))
    bus.emit(EventType.INVOCATION_REQUESTED, data={"api_key": "sk-123456789012345"})
    assert seen["api_key"].startswith("[redacted:")


def test_typed_subscription_filter() -> None:
    bus = EventBus()
    seen: list[str] = []
    bus.subscribe(
        lambda e: seen.append(e.type.value),
        event_types={EventType.INVOCATION_SUCCEEDED},
    )
    bus.emit(EventType.INVOCATION_REQUESTED)
    bus.emit(EventType.INVOCATION_SUCCEEDED)
    assert seen == ["invocation.succeeded"]


def test_collector_retention_bound() -> None:
    bus = EventBus()
    collector = InMemoryEventCollector(bus, retention=5)
    for i in range(20):
        bus.emit(EventType.INVOCATION_REQUESTED, data={"i": i})
    assert len(collector.events) == 5
    assert collector.events[-1].data["i"] == 19


# ---------------------------------------------------------------------------
# Permissions
# ---------------------------------------------------------------------------


def _request(**overrides) -> PermissionRequest:
    defaults = {
        "tool_name": "t",
        "capabilities": frozenset(),
        "arguments": {},
        "risk_level": RiskLevel.LOW,
        "tags": frozenset(),
    }
    defaults.update(overrides)
    return PermissionRequest(**defaults)


def test_default_policy_tiers() -> None:
    policy = DefaultPolicy()
    low = policy.evaluate(_request(risk_level=RiskLevel.LOW))
    medium = policy.evaluate(_request(risk_level=RiskLevel.MEDIUM))
    high = policy.evaluate(_request(risk_level=RiskLevel.HIGH))
    assert low.allowed
    assert medium.requires_approval
    assert high.denied


def test_explicit_rules_override_defaults() -> None:
    policy = DefaultPolicy(
        rules=[
            PolicyRule(
                name="allow-writer",
                effect=Effect.ALLOW,
                tools=["writer"],
                reason="trusted writer",
            )
        ]
    )
    assert policy.evaluate(_request(tool_name="writer", risk_level=RiskLevel.HIGH)).allowed


def test_rule_matching_by_capability_and_exclusion() -> None:
    rule = PolicyRule(
        name="net-approval",
        effect=Effect.APPROVAL_REQUIRED,
        capabilities=frozenset({"network.request"}),
        exclude_tools=("healthcheck",),
    )
    policy = RuleBasedPolicy([rule])
    request = _request(capabilities=frozenset({"network.request"}))
    assert policy.evaluate(request).requires_approval
    healthcheck = _request(tool_name="healthcheck", capabilities=frozenset({"network.request"}))
    assert policy.evaluate(healthcheck).effect == Effect.DENY  # default deny


def test_chained_policy_most_restrictive_wins() -> None:
    allow = RuleBasedPolicy([], default=PolicyDecision(effect=Effect.ALLOW, reason="all good"))
    approval = RuleBasedPolicy(
        [], default=PolicyDecision(effect=Effect.APPROVAL_REQUIRED, reason="needs human")
    )
    deny = RuleBasedPolicy([], default=PolicyDecision(effect=Effect.DENY, reason="no"))

    assert ChainedPolicy([allow, approval]).evaluate(_request()).requires_approval
    assert ChainedPolicy([allow, deny]).evaluate(_request()).denied
    assert ChainedPolicy([allow]).evaluate(_request()).allowed
    assert ChainedPolicy([approval, allow]).evaluate(_request()).requires_approval


def test_policy_serialization_round_trip() -> None:
    definition = {
        "type": "rule_based",
        "rules": [
            {"name": "allow-fs", "effect": "allow", "tools": ["fs.*"]},
            {
                "name": "deny-payments",
                "effect": "deny",
                "capabilities": ["payment.charge"],
            },
        ],
    }
    policy = policy_from_dict(definition)
    assert isinstance(policy, RuleBasedPolicy)
    assert policy.evaluate(_request(tool_name="fs.read")).allowed
    assert policy.evaluate(
        _request(tool_name="charge", capabilities=frozenset({"payment.charge"}))
    ).denied


def test_invalid_policy_definition_rejected() -> None:
    with pytest.raises(ValueError):
        policy_from_dict({"type": "rule_based", "rules": [{"name": "x", "effect": "maybe"}]})


# ---------------------------------------------------------------------------
# Approvals
# ---------------------------------------------------------------------------


def _approval_request(**overrides) -> ApprovalRequest:
    defaults = {
        "request_id": "req-1",
        "tool_name": "fs.write_text",
        "arguments": {"path": "a.txt"},
        "capabilities": frozenset({"filesystem.write"}),
        "reason": "medium risk",
        "risk_level": RiskLevel.MEDIUM,
        "invocation_id": "inv-1",
        "actor_id": None,
        "agent_id": None,
        "request_ttl": 300.0,
    }
    defaults.update(overrides)
    return ApprovalRequest(**defaults)


async def test_auto_deny_provider_denies() -> None:
    manager = ApprovalManager(AutoDenyProvider())
    request = manager.create_request(
        tool_name="t",
        arguments={},
        capabilities=frozenset(),
        decision=PolicyDecision(effect=Effect.APPROVAL_REQUIRED, reason="test"),
        risk_level=RiskLevel.MEDIUM,
    )
    decision = await manager.resolve(request)
    assert decision.approved is False
    with pytest.raises(Exception, match="denied"):
        manager.validate_decision(decision)


async def test_static_approve_then_expiry() -> None:
    manager = ApprovalManager(StaticProvider(approved=True))
    request = manager.create_request(
        tool_name="t",
        arguments={},
        capabilities=frozenset(),
        decision=PolicyDecision(effect=Effect.APPROVAL_REQUIRED, reason="test"),
        risk_level=RiskLevel.MEDIUM,
    )
    decision = await manager.resolve(request)
    manager.validate_decision(decision)  # fresh decision passes

    expired = ApprovalDecision(
        request_id=decision.request_id,
        approved=True,
        decided_by="test",
        decided_at=decision.decided_at - 120.0,
        decision_ttl=60.0,
    )
    from ghemud_agentkit.errors import ApprovalExpiredError

    with pytest.raises(ApprovalExpiredError):
        manager.validate_decision(expired)


async def test_request_ttl_enforced_on_stalled_provider() -> None:
    class StallProvider:
        async def decide(self, request):  # pragma: no cover - never returns
            await asyncio.sleep(999)

    manager = ApprovalManager(StallProvider())
    request = manager.create_request(
        tool_name="t",
        arguments={},
        capabilities=frozenset(),
        decision=PolicyDecision(effect=Effect.APPROVAL_REQUIRED, reason="test"),
        risk_level=RiskLevel.MEDIUM,
        request_ttl=0.05,
    )
    decision = await manager.resolve(request)
    assert decision.approved is False
    assert decision.decided_by == "timeout"


async def test_provider_failure_becomes_denial() -> None:
    class BrokenProvider:
        async def decide(self, request):
            raise ConnectionError("approval backend down")

    manager = ApprovalManager(BrokenProvider())
    request = manager.create_request(
        tool_name="t",
        arguments={},
        capabilities=frozenset(),
        decision=PolicyDecision(effect=Effect.APPROVAL_REQUIRED, reason="test"),
        risk_level=RiskLevel.MEDIUM,
    )
    decision = await manager.resolve(request)
    assert decision.approved is False
    assert decision.decided_by == "error"


async def test_programmatic_approve_deny_via_manager() -> None:
    events = EventBus()
    manager = ApprovalManager(events=events)
    collector = InMemoryEventCollector(events)
    request = manager.create_request(
        tool_name="t",
        arguments={},
        capabilities=frozenset(),
        decision=PolicyDecision(effect=Effect.APPROVAL_REQUIRED, reason="test"),
        risk_level=RiskLevel.MEDIUM,
    )
    manager.approve(request.request_id, decided_by="admin")
    decision = manager.get_decision(request.request_id)
    assert decision is not None and decision.approved
    manager.validate_decision(decision)

    assert manager.stats()["approved"] == 1
    granted = collector.of_type(EventType.APPROVAL_GRANTED)
    assert len(granted) == 1


async def test_double_decision_rejected() -> None:
    manager = ApprovalManager()
    request = manager.create_request(
        tool_name="t",
        arguments={},
        capabilities=frozenset(),
        decision=PolicyDecision(effect=Effect.APPROVAL_REQUIRED, reason="test"),
        risk_level=RiskLevel.MEDIUM,
    )
    manager.approve(request.request_id, decided_by="a")
    with pytest.raises(ValueError, match="already has a decision"):
        manager.deny(request.request_id, decided_by="b")


async def test_callback_provider_boolean_and_async() -> None:
    sync_provider = CallbackProvider(lambda req: True)
    decision = await sync_provider.decide(_approval_request())
    assert decision.approved

    async def async_decide(req):
        return False

    async_provider = CallbackProvider(async_decide)
    assert (await async_provider.decide(_approval_request())).approved is False


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------


def test_budget_reserve_commit_release() -> None:
    budget = Budget("calls", limit=2)
    budget.reserve()
    budget.reserve()
    with pytest.raises(BudgetExceededError):
        budget.reserve()
    budget.commit()
    budget.commit()
    with pytest.raises(BudgetExceededError):
        budget.reserve()


def test_budget_release_returns_capacity() -> None:
    budget = Budget("calls", limit=1)
    budget.reserve()
    budget.release()
    budget.reserve()  # capacity restored


def test_budget_set_partial_rollback_on_exhaustion() -> None:
    budgets = BudgetSet.create(tool_call_limit=5, cost_limit=1.0)
    budgets.reserve_tool_call(estimated_cost=0.5)  # tool_calls 1/5, cost 0.5/1.0
    with pytest.raises(BudgetExceededError):
        # cost would exceed 1.0; the tool_call reservation rolls back
        budgets.reserve_tool_call(estimated_cost=0.6)
    assert budgets.as_dict()["tool_calls"]["reserved"] == 1.0  # only first call
    budgets.reserve_tool_call(estimated_cost=0.0)  # zero-cost fits
    assert budgets.as_dict()["tool_calls"]["reserved"] == 2.0
    budgets.release_tool_call(estimated_cost=0.0)
    budgets.release_tool_call(estimated_cost=0.5)


def test_budget_state_report() -> None:
    budgets = BudgetSet.create(time_limit=10.0, tool_call_limit=3)
    budgets.reserve_tool_call()
    report = budgets.as_dict()
    assert report["tool_calls"]["reserved"] == 1.0
    assert report["tool_calls"]["remaining"] == 2.0


def test_time_budget_check() -> None:
    budgets = BudgetSet.create(time_limit=1.0)
    budgets.check_time(elapsed=0.5)
    with pytest.raises(BudgetExceededError):
        budgets.check_time(elapsed=1.5)


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def test_audit_chain_verifies_and_detects_tampering() -> None:
    sink = InMemoryAuditSink()
    for i in range(5):
        sink.record(
            invocation_id=f"inv-{i}",
            tool="t",
            policy_decision="allow",
            arguments={"n": i},
            result_status="succeeded",
        )
    ok, reason = sink.verify_chain()
    assert ok, reason

    # tamper with record 2's content
    records = list(sink.records)
    object.__setattr__(records[2], "tool", "evil")
    sink._records = records
    ok, reason = sink.verify_chain()
    assert not ok and "mismatch" in (reason or "")


def test_audit_hmac_signing_detects_foreign_chain() -> None:
    signed = InMemoryAuditSink(signing_key="secret-1")
    signed.record(
        invocation_id="i",
        tool="t",
        policy_decision="allow",
        arguments={},
        result_status="succeeded",
    )
    assert signed.verify_chain()[0]

    # attacker rewrites with their own key: verification under the real key fails
    forged = InMemoryAuditSink(signing_key="attacker")
    forged.record(
        invocation_id="i",
        tool="t",
        policy_decision="allow",
        arguments={},
        result_status="succeeded",
    )
    # verify forged records under the *legitimate* key
    ok, _ = signed.verify(list(forged.records))
    assert not ok


def test_audit_args_digest_stable_and_secret_free() -> None:
    digest_a = compute_args_digest({"api_key": "[redacted:x]", "query": "hello"})
    assert compute_args_digest({"api_key": "[redacted:x]", "query": "hello"}) == digest_a
    assert "sk-123456789012345678" not in digest_a
