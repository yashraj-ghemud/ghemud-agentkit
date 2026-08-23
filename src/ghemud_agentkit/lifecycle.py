"""Invocation lifecycle: a validated, append-only state machine.

States
------
::

    requested → validated → authorized ─┬→ queued → running ─┬→ succeeded
                                         │                    ├→ failed
                                         │                    ├→ timed_out
                                         │                    └→ cancelled
                                         └→ denied
    requested → validated → awaiting_approval → authorized
                                   └→ denied / expired
    requested → validated → denied   (policy refuses before approval)
    any non-terminal → cancelled     (cooperative cancellation)

Rules
-----
* Transitions are checked against an explicit table. An illegal transition is
  an **internal invariant violation** and raises :class:`LifecycleError` —
  never a silent no-op. If the runtime ever attempts an impossible
  transition, that is a bug we want to know about, not log-and-continue.
* Every transition is timestamped and emitted as a structured event carrying
  the *same* invocation ID (engineering requirement 8).
* The tracker is an audit artifact: ``history()`` returns immutable snapshots
  of the full transition log.
"""

from __future__ import annotations

import enum
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ghemud_agentkit.errors import LifecycleError

__all__ = ["TRANSITIONS", "InvocationState", "LifecycleTracker"]


class InvocationState(enum.Enum):
    """All possible states of a tool invocation."""

    REQUESTED = "requested"  # call received, nothing validated yet
    VALIDATED = "validated"  # arguments passed schema validation
    AUTHORIZED = "authorized"  # policy evaluated: allow
    AWAITING_APPROVAL = "awaiting_approval"  # policy requires human approval
    QUEUED = "queued"  # budget/concurrency reserved
    RUNNING = "running"  # tool code executing
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"
    DENIED = "denied"  # policy or approval refused

    @property
    def is_terminal(self) -> bool:
        return self in _TERMINAL_STATES

    @property
    def is_failure(self) -> bool:
        return self in {self.FAILED, self.TIMED_OUT, self.CANCELLED, self.DENIED}


_TERMINAL_STATES = frozenset(
    {
        InvocationState.SUCCEEDED,
        InvocationState.FAILED,
        InvocationState.TIMED_OUT,
        InvocationState.CANCELLED,
        InvocationState.DENIED,
    }
)

#: Legal transitions. Keys are source states; values are allowed targets.
TRANSITIONS: dict[InvocationState, frozenset[InvocationState]] = {
    InvocationState.REQUESTED: frozenset({InvocationState.VALIDATED, InvocationState.CANCELLED}),
    # Approval is a sub-state of the authorization phase: the policy has
    # spoken ("needs a human"), we are just waiting for one.
    InvocationState.VALIDATED: frozenset(
        {
            InvocationState.AUTHORIZED,
            InvocationState.AWAITING_APPROVAL,
            InvocationState.DENIED,
            InvocationState.CANCELLED,
        }
    ),
    InvocationState.AWAITING_APPROVAL: frozenset(
        {InvocationState.AUTHORIZED, InvocationState.DENIED, InvocationState.CANCELLED}
    ),
    InvocationState.AUTHORIZED: frozenset({InvocationState.QUEUED, InvocationState.CANCELLED}),
    InvocationState.QUEUED: frozenset(
        {InvocationState.RUNNING, InvocationState.CANCELLED, InvocationState.TIMED_OUT}
    ),
    # RUNNING may re-enter QUEUED *only* for retries of the same invocation
    # (a failed attempt goes back to the queue). This is the single place the
    # state machine loops, and it exists so retries keep full lifecycle
    # visibility instead of hiding inside the RUNNING state.
    InvocationState.RUNNING: frozenset(
        {
            InvocationState.SUCCEEDED,
            InvocationState.FAILED,
            InvocationState.TIMED_OUT,
            InvocationState.CANCELLED,
            InvocationState.QUEUED,
        }
    ),
    # Terminal states have no outgoing edges; CANCELLED is reachable from any
    # non-terminal state, expressed below via _ANY_STATE.
    InvocationState.SUCCEEDED: frozenset(),
    InvocationState.FAILED: frozenset(),
    InvocationState.TIMED_OUT: frozenset(),
    InvocationState.CANCELLED: frozenset(),
    InvocationState.DENIED: frozenset(),
}

_ANY_STATE: frozenset[InvocationState] = frozenset(
    {
        InvocationState.REQUESTED,
        InvocationState.VALIDATED,
        InvocationState.AUTHORIZED,
        InvocationState.AWAITING_APPROVAL,
        InvocationState.QUEUED,
    }
)


@dataclass(frozen=True)
class StateTransition:
    """One recorded lifecycle transition."""

    from_state: InvocationState
    to_state: InvocationState
    timestamp: float
    detail: str | None = None


@dataclass
class LifecycleTracker:
    """Tracks one invocation's state with validated transitions.

    Callbacks receive ``(invocation_id, transition)`` and must not raise —
    subscriber failures are logged and swallowed because observation must
    never break the invocation itself.
    """

    invocation_id: str
    _state: InvocationState = field(default=InvocationState.REQUESTED, init=False)
    _history: list[StateTransition] = field(default_factory=list, init=False)
    _listeners: list[Callable[[str, StateTransition], None]] = field(
        default_factory=list, init=False
    )
    _started_at: float = field(default_factory=time.monotonic, init=False)

    def __post_init__(self) -> None:
        pass

    @property
    def state(self) -> InvocationState:
        return self._state

    @property
    def is_terminal(self) -> bool:
        return self._state.is_terminal

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._started_at

    def on_transition(self, listener: Callable[[str, StateTransition], None]) -> None:
        """Register a listener called after every successful transition."""
        self._listeners.append(listener)

    def transition(
        self,
        to_state: InvocationState,
        *,
        detail: str | None = None,
    ) -> StateTransition:
        """Move to ``to_state`` or raise :class:`LifecycleError`.

        Cancellation is special-cased: ``cancelled`` is legal from every
        non-terminal state because cancellation must always be expressible.
        """
        if self._state.is_terminal:
            raise LifecycleError(
                f"invocation {self.invocation_id} is terminal ({self._state.value}); "
                f"cannot transition to {to_state.value}"
            )
        allowed = TRANSITIONS[self._state]
        if to_state is InvocationState.CANCELLED:
            if self._state not in _ANY_STATE and self._state is not InvocationState.RUNNING:
                raise LifecycleError(
                    f"illegal transition {self._state.value} -> cancelled for "
                    f"invocation {self.invocation_id}"
                )
        elif to_state not in allowed:
            raise LifecycleError(
                f"illegal transition {self._state.value} -> {to_state.value} for "
                f"invocation {self.invocation_id} (allowed: "
                f"{sorted(s.value for s in allowed) or 'none'})"
            )

        transition = StateTransition(
            from_state=self._state,
            to_state=to_state,
            timestamp=time.time(),
            detail=detail,
        )
        self._state = to_state
        self._history.append(transition)
        for listener in self._listeners:
            try:
                listener(self.invocation_id, transition)
            except Exception:
                import logging

                logging.getLogger("ghemud_agentkit.lifecycle").exception(
                    "lifecycle listener failed for invocation %s", self.invocation_id
                )
        return transition

    def history(self) -> tuple[StateTransition, ...]:
        """Immutable snapshot of all transitions."""
        return tuple(self._history)

    def as_dict(self) -> dict[str, Any]:
        return {
            "invocation_id": self.invocation_id,
            "state": self._state.value,
            "elapsed": round(self.elapsed, 6),
            "transitions": [
                {
                    "from": t.from_state.value,
                    "to": t.to_state.value,
                    "timestamp": t.timestamp,
                    "detail": t.detail,
                }
                for t in self._history
            ],
        }
