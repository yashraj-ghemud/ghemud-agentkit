"""Budgets: time, cost, and tool-call ceilings for loops and invocations.

Budgets are *reserved atomically before work starts*, not accounted after
the fact. A budget checked post-hoc cannot stop the 10,000th tool call from
starting; a reservation can. The reservation model also gives clean
rollback semantics: a failed dispatch releases its reservation so a retry
storm doesn't permanently eat the budget on work that never ran.

Concurrency note: reservations use a :class:`threading.Lock` (cheap,
loop-agnostic). Hold times are microseconds — no measurable contention at
the scale an in-process runtime operates.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from ghemud_agentkit.errors import BudgetExceededError

__all__ = ["Budget", "BudgetSet", "BudgetState"]


@dataclass
class BudgetState:
    """Live accounting for one budget dimension."""

    limit: float
    consumed: float = 0.0
    reserved: float = 0.0

    @property
    def total_committed(self) -> float:
        return self.consumed + self.reserved

    @property
    def remaining(self) -> float:
        return max(0.0, self.limit - self.total_committed)

    def as_dict(self) -> dict[str, Any]:
        return {
            "limit": self.limit,
            "consumed": round(self.consumed, 6),
            "reserved": round(self.reserved, 6),
            "remaining": round(self.remaining, 6),
        }


class Budget:
    """One dimension of budget with atomic reserve/commit/release."""

    def __init__(self, name: str, limit: float) -> None:
        self.name = name
        self._state = BudgetState(limit=limit)
        self._lock = threading.Lock()

    @property
    def limit(self) -> float:
        return self._state.limit

    @property
    def consumed(self) -> float:
        with self._lock:
            return self._state.consumed

    @property
    def exhausted(self) -> bool:
        with self._lock:
            return self._state.total_committed >= self._state.limit

    def reserve(self, amount: float = 1.0) -> None:
        """Atomically claim ``amount`` or raise :class:`BudgetExceededError`.

        Raises *before* any work starts — that is the entire point: budget
        exhaustion must prevent dispatch, not merely report it afterwards.
        """
        if amount < 0:
            raise ValueError("reservation amount must be non-negative")
        with self._lock:
            if self._state.total_committed + amount > self._state.limit + 1e-9:
                raise BudgetExceededError(
                    f"{self.name} budget exhausted: limit={self._state.limit}, "
                    f"committed={round(self._state.total_committed, 6)}, "
                    f"requested={amount}",
                    budget=self.name,
                    limit=self._state.limit,
                    consumed=self._state.total_committed,
                )
            self._state.reserved += amount

    def commit(self, amount: float = 1.0) -> None:
        """Convert a (default-sized) reservation into consumption.

        ``commit`` settles the standard reservation and records actual usage
        of ``amount`` — for time budgets the measured wall-clock duration,
        for count budgets exactly 1.
        """
        with self._lock:
            settle = min(self._state.reserved, 1.0)
            self._state.reserved -= settle
            self._state.consumed += amount

    def release(self, amount: float = 1.0) -> None:
        """Return an unused reservation (dispatch never started)."""
        with self._lock:
            self._state.reserved = max(0.0, self._state.reserved - amount)

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return self._state.as_dict()


@dataclass
class BudgetSet:
    """The three standard loop budgets bundled together.

    Any dimension with ``limit=None`` is unlimited. Passing all-``None``
    yields an unbounded set — allowed, but the agent loop will refuse to
    start without *at least one* bound (iteration cap) unless explicitly
    overridden, because an unbounded model-tool loop is a fork bomb with a
    friendly face.
    """

    time_budget: Budget | None = field(default=None)
    cost_budget: Budget | None = None
    tool_call_budget: Budget | None = None

    @classmethod
    def create(
        cls,
        *,
        time_limit: float | None = None,
        cost_limit: float | None = None,
        tool_call_limit: int | None = None,
    ) -> BudgetSet:
        return cls(
            time_budget=Budget("time", time_limit) if time_limit is not None else None,
            cost_budget=Budget("cost", cost_limit) if cost_limit is not None else None,
            tool_call_budget=Budget("tool_calls", float(tool_call_limit))
            if tool_call_limit is not None
            else None,
        )

    def reserve_tool_call(self, *, estimated_cost: float = 0.0) -> None:
        """Reserve one tool call across all dimensions atomically-ish.

        Reservations are taken in a fixed order and rolled back on failure,
        so a partial reservation can never leak.
        """
        taken: list[Budget] = []
        try:
            if self.tool_call_budget is not None:
                self.tool_call_budget.reserve(1.0)
                taken.append(self.tool_call_budget)
            if self.cost_budget is not None and estimated_cost > 0:
                self.cost_budget.reserve(estimated_cost)
                taken.append(self.cost_budget)
        except BudgetExceededError:
            for budget in reversed(taken):
                budget.release(1.0)
            raise

    def commit_tool_call(self, *, actual_cost: float = 0.0, duration: float = 0.0) -> None:
        if self.tool_call_budget is not None:
            self.tool_call_budget.commit(1.0)
        if self.cost_budget is not None:
            self.cost_budget.commit(max(actual_cost, 0.0))
        if self.time_budget is not None:
            self.time_budget.commit(duration)

    def release_tool_call(self, *, estimated_cost: float = 0.0) -> None:
        if self.tool_call_budget is not None:
            self.tool_call_budget.release(1.0)
        if self.cost_budget is not None and estimated_cost > 0:
            self.cost_budget.release(estimated_cost)

    def check_time(self, *, elapsed: float) -> None:
        """Account elapsed wall-clock time against the time budget."""
        if self.time_budget is not None:
            with self.time_budget._lock:
                self.time_budget._state.consumed = max(self.time_budget._state.consumed, elapsed)
            if self.time_budget.exhausted:
                raise BudgetExceededError(
                    f"time budget exhausted: limit={self.time_budget.limit}, elapsed={elapsed:.3f}",
                    budget="time",
                    limit=self.time_budget.limit,
                    consumed=elapsed,
                )

    def as_dict(self) -> dict[str, Any]:
        return {
            "time": self.time_budget.as_dict() if self.time_budget else None,
            "cost": self.cost_budget.as_dict() if self.cost_budget else None,
            "tool_calls": self.tool_call_budget.as_dict() if self.tool_call_budget else None,
        }
