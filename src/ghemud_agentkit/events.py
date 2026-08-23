"""Structured observability: typed events, dispatch, and collectors.

Every observable moment in an invocation's life emits one event. Events are
plain data (frozen dataclasses), so they serialize, replay, and diff cleanly.
Subscribers are synchronous callables — the runtime emits from its own
context, which keeps ordering deterministic and avoids fan-out surprises.

Mandatory redaction: event ``data`` passes through
:func:`ghemud_agentkit.schema.redaction.redact_value` **at emission time**, before
any subscriber sees it. A subscriber therefore cannot accidentally log a
secret, and neither can a downstream exporter (engineering requirement 5).
"""

from __future__ import annotations

import enum
import logging
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ghemud_agentkit.schema.redaction import redact_value

__all__ = [
    "Event",
    "EventBus",
    "EventQuery",
    "EventType",
    "InMemoryEventCollector",
    "LoggingEventSubscriber",
]


class EventType(enum.Enum):
    """All runtime-emitted event types.

    The set is closed: adding a type is a public API change because consumers
    switch on it.
    """

    INVOCATION_REQUESTED = "invocation.requested"
    INVOCATION_VALIDATED = "invocation.validated"
    INVOCATION_AUTHORIZED = "invocation.authorized"
    INVOCATION_DENIED = "invocation.denied"
    APPROVAL_REQUESTED = "approval.requested"
    APPROVAL_GRANTED = "approval.granted"
    APPROVAL_DENIED = "approval.denied"
    APPROVAL_EXPIRED = "approval.expired"
    INVOCATION_QUEUED = "invocation.queued"
    INVOCATION_RUNNING = "invocation.running"
    INVOCATION_SUCCEEDED = "invocation.succeeded"
    INVOCATION_FAILED = "invocation.failed"
    INVOCATION_CANCELLED = "invocation.cancelled"
    INVOCATION_TIMED_OUT = "invocation.timed_out"
    RETRY_SCHEDULED = "retry.scheduled"
    BUDGET_EXHAUSTED = "budget.exhausted"
    RATE_LIMITED = "rate.limited"
    MODEL_REQUEST = "model.request"
    MODEL_RESPONSE = "model.response"
    LOOP_STARTED = "loop.started"
    LOOP_COMPLETED = "loop.completed"
    RUNTIME_SHUTDOWN = "runtime.shutdown"
    INTERNAL_ERROR = "runtime.internal_error"


@dataclass(frozen=True)
class Event:
    """One structured event. ``data`` is redacted at construction."""

    type: EventType
    timestamp: float
    invocation_id: str | None
    data: Mapping[str, Any]
    sequence: int = 0

    @classmethod
    def create(
        cls,
        type_: EventType,
        *,
        invocation_id: str | None = None,
        data: Mapping[str, Any] | None = None,
        sequence: int = 0,
    ) -> Event:
        return cls(
            type=type_,
            timestamp=time.time(),
            invocation_id=invocation_id,
            data=redact_value(dict(data or {})),
            sequence=sequence,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "timestamp": self.timestamp,
            "invocation_id": self.invocation_id,
            "data": dict(self.data),
            "sequence": self.sequence,
        }


Subscriber = Callable[[Event], None]


class EventBus:
    """Fan-out dispatcher with subscriber isolation.

    Guarantees:

    * A raising subscriber is logged and skipped — observability must never
      take down execution, and one bad exporter must never starve the rest.
    * Thread-safe registration/emission: sync tools run on worker threads and
      emit completion events from there.
    * Emission is synchronous and ordered per emitter; global ordering is
      only guaranteed within a single event loop.
    """

    def __init__(self, *, logger: logging.Logger | None = None) -> None:
        self._subscribers: list[Subscriber] = []
        self._by_type: dict[EventType, list[Subscriber]] = defaultdict(list)
        self._lock = threading.RLock()
        self._sequence = 0
        self._logger = logger or logging.getLogger("ghemud_agentkit.events")

    def subscribe(
        self, subscriber: Subscriber, *, event_types: set[EventType] | None = None
    ) -> None:
        """Register a subscriber, optionally filtered to specific types."""
        with self._lock:
            if event_types is None:
                self._subscribers.append(subscriber)
            else:
                for type_ in event_types:
                    self._by_type[type_].append(subscriber)

    def unsubscribe(self, subscriber: Subscriber) -> None:
        with self._lock:
            self._subscribers = [s for s in self._subscribers if s is not subscriber]
            for type_, subscribers in self._by_type.items():
                self._by_type[type_] = [s for s in subscribers if s is not subscriber]

    def emit(
        self,
        type_: EventType,
        *,
        invocation_id: str | None = None,
        data: Mapping[str, Any] | None = None,
    ) -> Event:
        """Build (with redaction), dispatch, and return the event."""
        with self._lock:
            self._sequence += 1
            sequence = self._sequence
            subscribers = list(self._subscribers)
            subscribers.extend(self._by_type.get(type_, ()))

        event = Event.create(
            type_,
            invocation_id=invocation_id,
            data=data,
            sequence=sequence,
        )
        for subscriber in subscribers:
            try:
                subscriber(event)
            except Exception:
                self._logger.exception(
                    "event subscriber %r failed on %s",
                    getattr(subscriber, "__name__", subscriber),
                    type_.value,
                )
        return event

    @property
    def sequence(self) -> int:
        with self._lock:
            return self._sequence


class InMemoryEventCollector:
    """Retention-bounded in-memory event sink.

    The default collector for tests and debugging. Retention is capped (ring
    buffer) so long-running processes cannot grow unboundedly — an
    observability feature that OOMs the host is not an observability feature.
    """

    def __init__(self, bus: EventBus, *, retention: int = 10_000) -> None:
        self._events: list[Event] = []
        self._retention = retention
        self._lock = threading.Lock()
        bus.subscribe(self._on_event)

    def _on_event(self, event: Event) -> None:
        with self._lock:
            self._events.append(event)
            if len(self._events) > self._retention:
                del self._events[: len(self._events) - self._retention]

    @property
    def events(self) -> tuple[Event, ...]:
        with self._lock:
            return tuple(self._events)

    def for_invocation(self, invocation_id: str) -> tuple[Event, ...]:
        with self._lock:
            return tuple(e for e in self._events if e.invocation_id == invocation_id)

    def of_type(self, *types: EventType) -> tuple[Event, ...]:
        wanted = set(types)
        with self._lock:
            return tuple(e for e in self._events if e.type in wanted)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def dump(self) -> list[dict[str, Any]]:
        return [event.as_dict() for event in self.events]


class LoggingEventSubscriber:
    """Bridge events to the standard :mod:`logging` module.

    Events land at DEBUG by default; failures and denials at WARNING so
    operators see security-relevant activity without enabling debug logging.
    """

    _WARNING_TYPES = frozenset(
        {
            EventType.INVOCATION_DENIED,
            EventType.APPROVAL_DENIED,
            EventType.APPROVAL_EXPIRED,
            EventType.BUDGET_EXHAUSTED,
            EventType.INVOCATION_FAILED,
            EventType.INVOCATION_TIMED_OUT,
            EventType.INTERNAL_ERROR,
        }
    )

    def __init__(self, bus: EventBus, *, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("ghemud_agentkit")
        bus.subscribe(self._on_event)

    def _on_event(self, event: Event) -> None:
        level = logging.WARNING if event.type in self._WARNING_TYPES else logging.DEBUG
        self._logger.log(
            level,
            "event=%s invocation=%s data=%s",
            event.type.value,
            event.invocation_id,
            dict(event.data),
        )


@dataclass(frozen=True)
class EventQuery:
    """Reusable filter for event collectors (used by the CLI ``trace``)."""

    invocation_id: str | None = None
    types: frozenset[EventType] = field(default_factory=frozenset)
    since: float | None = None
    until: float | None = None

    def matches(self, event: Event) -> bool:
        if self.invocation_id is not None and event.invocation_id != self.invocation_id:
            return False
        if self.types and event.type not in self.types:
            return False
        if self.since is not None and event.timestamp < self.since:
            return False
        return not (self.until is not None and event.timestamp > self.until)
