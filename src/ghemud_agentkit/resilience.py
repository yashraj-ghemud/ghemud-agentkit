"""Retry policies with bounded exponential backoff and jitter.

The retry engine is deliberately conservative:

* **Only idempotent or explicitly-retryable tools may retry at all.** A
  retried ``charge_card`` is a double charge; Ghemud AgentKit makes that impossible
  by configuration rather than by hope (engineering requirement 7).
* **Failure classification decides retryability**, not blanket exception
  catching: validation failures and policy denials are never retried
  (retrying an unauthorized call is an authorization bypass attempt),
  transient/timeout/rate-limit failures are.
* **Backoff is bounded with full jitter** (AWS-style) so concurrent retries
  cannot phase-lock into a thundering herd.
"""

from __future__ import annotations

import asyncio
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any

from ghemud_agentkit.results import FailureKind

__all__ = ["RetryController", "RetryOutcome", "RetryPolicy", "classify_exception"]


def classify_exception(exc: BaseException) -> FailureKind:
    """Map an exception to its failure kind (retry decisions derive from it)."""
    import ghemud_agentkit.errors as errors

    if isinstance(exc, (errors.ArgumentValidationError, errors.SchemaGenerationError)):
        return FailureKind.VALIDATION
    if isinstance(exc, errors.ApprovalDeniedError):
        return FailureKind.APPROVAL
    if isinstance(exc, errors.ApprovalExpiredError):
        return FailureKind.APPROVAL
    if isinstance(exc, errors.ApprovalTimeoutError):
        return FailureKind.APPROVAL
    if isinstance(exc, errors.PolicyDeniedError):
        return FailureKind.POLICY
    if isinstance(exc, errors.ToolTimeoutError):
        return FailureKind.TIMEOUT
    if isinstance(exc, errors.BudgetExceededError):
        return FailureKind.BUDGET
    if isinstance(exc, errors.RateLimitExceededError):
        return FailureKind.RATE_LIMIT
    if isinstance(exc, (errors.CancelledError, asyncio.CancelledError)):
        return FailureKind.CANCELLED
    if isinstance(exc, errors.ToolNotFoundError):
        return FailureKind.NOT_FOUND
    if isinstance(exc, (errors.GhemudAgentKitError,)):
        return FailureKind.INTERNAL
    # OSError is a broad family: FileNotFoundError / PermissionError and
    # friends are PERMANENT conditions — retrying cannot fix a missing file
    # or bad permissions, and treating them as transient would retry a
    # doomed call. Only genuinely transient I/O failures map to TRANSIENT.
    if isinstance(
        exc,
        (
            FileNotFoundError,
            PermissionError,
            NotADirectoryError,
            IsADirectoryError,
            FileExistsError,
            InterruptedError,
        ),
    ):
        return FailureKind.APPLICATION
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return FailureKind.TRANSIENT
    return FailureKind.APPLICATION


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff with full jitter.

    ``max_attempts`` counts *total* attempts (1 = never retry). Delay between
    attempts is ``min(max_delay, base * 2**(attempt-1))`` jittered uniformly
    in ``[0, computed]`` (full jitter). A zero-``jitter`` policy is
    deterministic — useful for tests and for proving timing behavior.
    """

    max_attempts: int = 3
    base_delay: float = 0.1
    max_delay: float = 5.0
    jitter: bool = True
    retryable_kinds: frozenset[FailureKind] = field(
        default_factory=lambda: frozenset({FailureKind.TRANSIENT, FailureKind.RATE_LIMIT})
    )

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("delays must be non-negative")
        if self.max_delay < self.base_delay and self.max_delay > 0:
            raise ValueError("max_delay must be >= base_delay")

    def delay_for(self, attempt: int, *, rng: random.Random | None = None) -> float:
        """Backoff delay before ``attempt`` (1-indexed: attempt 2 is the first retry)."""
        exponential = self.base_delay * (2 ** max(0, attempt - 1))
        capped = float(min(self.max_delay, exponential))
        if not self.jitter:
            return capped
        if rng is not None:
            return rng.uniform(0, capped)
        return random.uniform(0, capped)

    def total_worst_case_delay(self) -> float:
        """Upper bound on cumulative retry delay (for budget planning)."""
        return sum(
            self.delay_for(attempt, rng=_DeterministicRng())
            if self.jitter
            else self.delay_for(attempt)
            for attempt in range(2, self.max_attempts + 1)
        )


class _DeterministicRng(random.Random):
    """Jitter at its ceiling — used to compute worst-case timing budgets."""

    def uniform(self, a: float, b: float) -> float:
        return b


@dataclass(frozen=True)
class RetryOutcome:
    """Decision returned by :class:`RetryController` after a failure."""

    should_retry: bool
    attempt: int
    delay: float
    reason: str
    kind: FailureKind

    def as_dict(self) -> dict[str, Any]:
        return {
            "should_retry": self.should_retry,
            "attempt": self.attempt,
            "delay": round(self.delay, 4),
            "reason": self.reason,
            "kind": self.kind.value,
        }


class RetryController:
    """Stateful per-invocation retry decider.

    The controller encodes the two-gate retry rule:

    1. failure kind ∈ ``policy.retryable_kinds`` (or the kind is inherently
       retryable per its :attr:`~ghemud_agentkit.results.FailureKind.retryable`
       flag), and
    2. the tool declared ``retryable`` (which :class:`ToolSpec` only permits
       for idempotent tools).

    Gate 2 is checked once at construction; gate 1 per failure.
    """

    def __init__(
        self,
        policy: RetryPolicy,
        *,
        tool_retryable: bool,
        deadline: float | None = None,
    ) -> None:
        self._policy = policy
        self._tool_retryable = tool_retryable
        self._deadline = deadline
        self._attempt = 0

    @property
    def attempt(self) -> int:
        return self._attempt

    def on_attempt_started(self) -> int:
        self._attempt += 1
        return self._attempt

    def on_failure(self, exc: BaseException) -> RetryOutcome:
        kind = classify_exception(exc)
        attempt = max(1, self._attempt)

        if not self._tool_retryable:
            return RetryOutcome(
                should_retry=False,
                attempt=attempt,
                delay=0.0,
                reason="tool is not retryable (not idempotent / not marked retryable)",
                kind=kind,
            )
        if kind in (
            FailureKind.VALIDATION,
            FailureKind.POLICY,
            FailureKind.APPROVAL,
            FailureKind.CANCELLED,
            FailureKind.BUDGET,
            FailureKind.NOT_FOUND,
            FailureKind.INTERNAL,
        ):
            return RetryOutcome(
                should_retry=False,
                attempt=attempt,
                delay=0.0,
                reason=f"{kind.value} failures are never retried",
                kind=kind,
            )
        if kind not in self._policy.retryable_kinds and not kind.retryable:
            return RetryOutcome(
                should_retry=False,
                attempt=attempt,
                delay=0.0,
                reason=f"{kind.value} failures are not in the retryable set",
                kind=kind,
            )
        if attempt >= self._policy.max_attempts:
            return RetryOutcome(
                should_retry=False,
                attempt=attempt,
                delay=0.0,
                reason=f"max attempts ({self._policy.max_attempts}) exhausted",
                kind=kind,
            )
        delay = self._policy.delay_for(attempt + 1)
        if self._deadline is not None:
            remaining = self._deadline - time.monotonic()
            if remaining <= delay + 0.001:
                return RetryOutcome(
                    should_retry=False,
                    attempt=attempt,
                    delay=0.0,
                    reason=f"retry would exceed the invocation deadline ({remaining:.3f}s left)",
                    kind=kind,
                )
            delay = min(delay, max(0.0, remaining - 0.001))
        if math.isnan(delay) or delay < 0:  # defensive
            delay = 0.0
        return RetryOutcome(
            should_retry=True,
            attempt=attempt,
            delay=delay,
            reason=f"{kind.value} failure; retrying (attempt {attempt + 1}/"
            f"{self._policy.max_attempts})",
            kind=kind,
        )
