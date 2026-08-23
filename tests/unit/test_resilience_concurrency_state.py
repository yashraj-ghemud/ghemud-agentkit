"""Resilience, concurrency, state, and security-guard unit tests."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from ghemud_agentkit.concurrency import ConcurrencyLimiter, ExecutorPool, TokenBucketRateLimiter
from ghemud_agentkit.errors import RateLimitExceededError, StateError
from ghemud_agentkit.resilience import RetryController, RetryPolicy, classify_exception
from ghemud_agentkit.results import FailureKind
from ghemud_agentkit.security import PathGuard, scan_mapping_for_secrets, scan_text_for_secrets
from ghemud_agentkit.state import InMemoryStateStore, NamespacedStateView

# ---------------------------------------------------------------------------
# Retry classification
# ---------------------------------------------------------------------------


def test_classification_mapping() -> None:
    from ghemud_agentkit.errors import (
        ApprovalDeniedError,
        ArgumentValidationError,
        BudgetExceededError,
        PolicyDeniedError,
        RateLimitExceededError,
        ToolNotFoundError,
        ToolTimeoutError,
    )

    assert classify_exception(ArgumentValidationError("x")) is FailureKind.VALIDATION
    assert classify_exception(PolicyDeniedError("x")) is FailureKind.POLICY
    assert classify_exception(ApprovalDeniedError("x")) is FailureKind.APPROVAL
    assert classify_exception(ToolTimeoutError("x")) is FailureKind.TIMEOUT
    assert (
        classify_exception(BudgetExceededError("x", budget="b", limit=1, consumed=1))
        is FailureKind.BUDGET
    )
    assert classify_exception(RateLimitExceededError("x")) is FailureKind.RATE_LIMIT
    assert classify_exception(ToolNotFoundError("x")) is FailureKind.NOT_FOUND
    assert classify_exception(ConnectionError("x")) is FailureKind.TRANSIENT
    assert classify_exception(ValueError("app bug")) is FailureKind.APPLICATION
    # Permanent OSErrors are application errors, NOT retryable transient ones
    # (regression: FileNotFoundError was previously classified transient,
    # causing doomed retries of missing-file reads).
    assert classify_exception(FileNotFoundError("x")) is FailureKind.APPLICATION
    assert classify_exception(PermissionError("x")) is FailureKind.APPLICATION
    assert classify_exception(NotADirectoryError("x")) is FailureKind.APPLICATION


def test_non_retryable_tool_never_retries() -> None:
    controller = RetryController(RetryPolicy(), tool_retryable=False)
    outcome = controller.on_failure(ConnectionError("db down"))
    assert outcome.should_retry is False
    assert "not retryable" in outcome.reason


def test_validation_and_policy_never_retried() -> None:
    from ghemud_agentkit.errors import ArgumentValidationError, PolicyDeniedError

    controller = RetryController(RetryPolicy(), tool_retryable=True)
    assert controller.on_failure(ArgumentValidationError("x")).should_retry is False
    assert controller.on_failure(PolicyDeniedError("x")).should_retry is False


def test_transient_failures_retry_up_to_max_attempts() -> None:
    policy = RetryPolicy(max_attempts=3, base_delay=0.0, jitter=False)
    controller = RetryController(policy, tool_retryable=True)
    controller.on_attempt_started()  # attempt 1
    assert controller.on_failure(ConnectionError("x")).should_retry is True
    controller.on_attempt_started()  # attempt 2
    assert controller.on_failure(ConnectionError("x")).should_retry is True
    controller.on_attempt_started()  # attempt 3
    final = controller.on_failure(ConnectionError("x"))
    assert final.should_retry is False
    assert "exhausted" in final.reason


def test_backoff_is_bounded_and_jittered() -> None:
    policy = RetryPolicy(max_attempts=10, base_delay=0.1, max_delay=1.0, jitter=True)
    deterministic = RetryPolicy(max_attempts=10, base_delay=0.1, max_delay=1.0, jitter=False)
    assert deterministic.delay_for(5) == 1.0  # capped
    delays = {policy.delay_for(5) for _ in range(20)}
    assert len(delays) > 1  # jitter produces variety
    assert all(0 <= d <= 1.0 for d in delays)


def test_retry_respects_deadline() -> None:
    policy = RetryPolicy(max_attempts=5, base_delay=10.0, max_delay=30.0, jitter=False)
    deadline = time.monotonic() + 0.5
    controller = RetryController(policy, tool_retryable=True, deadline=deadline)
    outcome = controller.on_failure(ConnectionError("x"))
    assert outcome.should_retry is False
    assert "deadline" in outcome.reason


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


async def test_concurrency_limiter_caps_parallelism() -> None:
    limiter = ConcurrencyLimiter(global_limit=2)
    active = 0
    peak = 0
    lock = threading.Lock()

    async def worker() -> None:
        nonlocal active, peak
        lease = await limiter.acquire("tool")
        try:
            with lock:
                active += 1
                peak = max(peak, active)
            await asyncio.sleep(0.05)
        finally:
            lease.release()
            with lock:
                active -= 1

    await asyncio.gather(*(worker() for _ in range(6)))
    assert peak == 2


async def test_per_tool_limit_independent_of_global() -> None:
    limiter = ConcurrencyLimiter(global_limit=10, per_tool_limit=1)
    order: list[str] = []

    async def worker(name: str) -> None:
        lease = await limiter.acquire("solo_tool")
        order.append(f"{name}:start")
        await asyncio.sleep(0.02)
        order.append(f"{name}:end")
        lease.release()

    await asyncio.gather(worker("a"), worker("b"))
    # serialized: a starts and ends before b starts
    assert order == ["a:start", "a:end", "b:start", "b:end"]


async def test_rate_limiter_burst_then_throttle() -> None:
    limiter = TokenBucketRateLimiter(requests_per_minute=6000, burst=3)
    assert limiter.try_acquire()  # 3 burst tokens
    assert limiter.try_acquire()
    assert limiter.try_acquire()
    with pytest.raises(RateLimitExceededError):
        limiter.acquire_or_raise()


def test_rate_limiter_refills_over_time() -> None:
    limiter = TokenBucketRateLimiter(requests_per_minute=6000, burst=1)
    assert limiter.try_acquire()
    assert not limiter.try_acquire()
    time.sleep(0.02)  # 100ms worth of refill at 100 tokens/sec
    assert limiter.try_acquire()


def test_executor_pool_reports_in_flight_and_drains() -> None:
    pool = ExecutorPool(max_workers=2)
    started = threading.Event()
    release = threading.Event()

    def slow() -> None:
        started.set()
        release.wait(timeout=5)

    future = pool._executor.submit(slow)
    assert started.wait(timeout=2)
    pool.track("inv-1", "slow_tool")
    assert pool.in_flight() == {"inv-1": "slow_tool"}
    release.set()
    future.result(timeout=2)
    pool.untrack("inv-1")
    remaining = pool.shutdown(wait=True, timeout=2)
    assert remaining == {}


def test_executor_pool_rejects_tracking_after_shutdown() -> None:
    pool = ExecutorPool(max_workers=1)
    pool.shutdown(wait=True)
    with pytest.raises(RuntimeError):
        pool.track("inv-x", "tool")


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def test_state_store_roundtrip() -> None:
    store = InMemoryStateStore()
    store.set("k", {"nested": [1, 2, 3]})
    assert store.get("k") == {"nested": [1, 2, 3]}
    snapshot = store.snapshot()
    store.set("k", "changed")
    store.restore(snapshot)
    assert store.get("k") == {"nested": [1, 2, 3]}


def test_state_store_rejects_unserializable() -> None:
    store = InMemoryStateStore()
    with pytest.raises(StateError):
        store.set("bad", object())


def test_state_store_delete_missing_raises() -> None:
    store = InMemoryStateStore()
    with pytest.raises(StateError):
        store.delete("nope")


def test_namespaced_view_isolation() -> None:
    backing = InMemoryStateStore()
    view_a = NamespacedStateView(backing, "inv-a")
    view_b = NamespacedStateView(backing, "inv-b")
    view_a.set("counter", 1)
    view_b.set("counter", 2)
    assert view_a.get("counter") == 1
    assert view_b.get("counter") == 2
    assert view_a.keys() == ["counter"]
    # tools cannot enumerate another invocation's keys
    assert "inv-b:counter" not in view_a.snapshot()


# ---------------------------------------------------------------------------
# Security guards
# ---------------------------------------------------------------------------


def test_path_guard_allows_inside_roots(tmp_path) -> None:
    guard = PathGuard([tmp_path])
    resolved = guard.resolve("sub/file.txt")
    assert str(resolved).startswith(str(tmp_path))
    assert guard.is_allowed(str(tmp_path / "x"))


def test_path_guard_blocks_traversal(tmp_path) -> None:
    guard = PathGuard([tmp_path])
    from ghemud_agentkit.errors import SecurityError

    with pytest.raises(SecurityError):
        guard.resolve("../../etc/passwd")
    with pytest.raises(SecurityError):
        guard.resolve("/etc/passwd")


def test_path_guard_blocks_nul_and_empty(tmp_path) -> None:
    guard = PathGuard([tmp_path])
    from ghemud_agentkit.errors import SecurityError

    with pytest.raises(SecurityError):
        guard.resolve("")
    with pytest.raises(SecurityError):
        guard.resolve("file\x00.txt")


def test_path_guard_multiple_roots(tmp_path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    guard = PathGuard([tmp_path / "a", other])
    (tmp_path / "a").mkdir()
    assert guard.is_allowed("f")  # relative -> first root
    assert guard.is_allowed(str(other / "f"))


def test_secret_scanning_detects_common_credentials() -> None:
    text = "AKIAIOSFODNN7EXAMPLE and ghp_" + "a" * 36 + " and user@corp.com"
    findings = scan_text_for_secrets(text)
    kinds = {f["kind"] for f in findings}
    assert "aws_access_key" in kinds
    assert "github_token" in kinds
    assert "email_address" in kinds
    # previews never contain the full secret
    for finding in findings:
        assert "a" * 30 not in str(finding)


def test_secret_scanning_deep_mapping() -> None:
    content = {"log": "connected with AKIAIOSFODNN7EXAMPLE", "nested": {"jwt": "x" * 5}}
    findings = scan_mapping_for_secrets(content)
    assert any(f["kind"] == "aws_access_key" for f in findings)
