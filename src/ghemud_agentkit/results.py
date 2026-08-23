"""Normalized tool results.

Every tool return value — success or failure — is normalized into a
:class:`ToolResult` before it is shown to a model, logged, or audited. This is
the boundary where three different concerns are kept apart:

1. **Structured content** (``content``): JSON-able data the model consumes.
2. **Human text** (``human_text``): operator-facing prose; redacted
   separately.
3. **Error information** (``error``): class name, sanitized message, failure
   kind. Raw Python tracebacks are deliberately **not** model-visible by
   default — a traceback is a stack of internal module paths, and models have
   been convincingly manipulated via error text. Full tracebacks are kept
   server-side in events when ``include_debug`` is enabled.

Streaming is an *extension*: :class:`StreamingToolResult` exposes an async
iterator that yields :class:`StreamChunk` objects and finishes with a
terminal :class:`ToolResult`. Non-streaming consumers simply ``await
result.final()`` — the two styles compose without breaking either consumer.
"""

from __future__ import annotations

import enum
from collections.abc import AsyncIterable, AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ghemud_agentkit.schema.redaction import redact_text, redact_value

__all__ = [
    "ErrorInfo",
    "FailureKind",
    "ResultStatus",
    "StreamChunk",
    "StreamingToolResult",
    "ToolResult",
    "error_result",
    "success_result",
]


class ResultStatus(enum.Enum):
    """Coarse outcome of an invocation."""

    SUCCESS = "success"
    ERROR = "error"


class FailureKind(enum.Enum):
    """Why an invocation failed — drives retry decisions and audit classes."""

    VALIDATION = "validation"  # untrusted arguments rejected
    POLICY = "policy"  # permission denied (fatal, not retryable)
    APPROVAL = "approval"  # human approval denied/expired/timeout
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    BUDGET = "budget"  # time/cost/tool-call budget exhausted
    RATE_LIMIT = "rate_limit"
    TRANSIENT = "transient"  # infrastructure-ish, retryable
    APPLICATION = "application"  # the tool itself raised
    NOT_FOUND = "not_found"  # unknown tool name
    INTERNAL = "internal"  # runtime invariant broke — report a bug

    @property
    def retryable(self) -> bool:
        return self in {self.TRANSIENT, self.TIMEOUT, self.RATE_LIMIT}


# Errors that map to each failure kind, used by the runtime's classifier.
_KIND_BY_EXCEPTION: dict[type[BaseException], FailureKind] = {}


@dataclass(frozen=True)
class ErrorInfo:
    """Sanitized, model-safe error description."""

    kind: FailureKind
    message: str
    exception_class: str = ""
    retryable: bool = False
    detail: Mapping[str, Any] | None = None

    @classmethod
    def from_exception(
        cls,
        exc: BaseException,
        *,
        kind: FailureKind,
        include_detail: bool = False,
    ) -> ErrorInfo:
        """Build an ErrorInfo from an exception without leaking internals.

        The message is the exception's string form with secret-shaped
        substrings masked. The traceback is *not* captured here — it lives in
        the runtime's debug events only.
        """
        message = redact_text(str(exc) or exc.__class__.__name__)
        detail: Mapping[str, Any] | None = None
        raw_context = getattr(exc, "context", None)
        if include_detail and isinstance(raw_context, Mapping):
            detail = redact_value(dict(raw_context))
        return cls(
            kind=kind,
            message=message[:1000],
            exception_class=exc.__class__.__name__,
            retryable=kind.retryable,
            detail=detail,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "message": self.message,
            "exception_class": self.exception_class,
            "retryable": self.retryable,
            "detail": dict(self.detail) if self.detail else None,
        }


@dataclass(frozen=True)
class ToolResult:
    """Normalized outcome of a single tool invocation."""

    status: ResultStatus
    content: Any = None
    human_text: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    error: ErrorInfo | None = None
    invocation_id: str | None = None
    tool_name: str | None = None
    duration: float | None = None
    attempts: int = 1

    @property
    def ok(self) -> bool:
        return self.status is ResultStatus.SUCCESS

    def as_dict(self, *, include_debug: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "status": self.status.value,
            "tool": self.tool_name,
            "invocation_id": self.invocation_id,
            "content": redact_value(self.content),
            "human_text": self.human_text,
            "duration": self.duration,
            "attempts": self.attempts,
        }
        if self.error is not None:
            data["error"] = self.error.as_dict()
        if include_debug:
            data["metadata"] = dict(self.metadata)
        return data

    def for_model(self) -> dict[str, Any]:
        """The model-facing projection: no metadata, no debug, redacted."""
        projection: dict[str, Any] = {
            "tool": self.tool_name,
            "invocation_id": self.invocation_id,
            "status": self.status.value,
        }
        if self.ok:
            projection["content"] = redact_value(self.content)
        elif self.error is not None:
            projection["error"] = {
                "kind": self.error.kind.value,
                "message": self.error.message,
                "retryable": self.error.retryable,
            }
        if self.human_text:
            projection["text"] = redact_text(self.human_text)
        return projection


def success_result(
    content: Any,
    *,
    human_text: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    invocation_id: str | None = None,
    tool_name: str | None = None,
    duration: float | None = None,
    attempts: int = 1,
) -> ToolResult:
    return ToolResult(
        status=ResultStatus.SUCCESS,
        content=content,
        human_text=human_text,
        metadata=metadata or {},
        invocation_id=invocation_id,
        tool_name=tool_name,
        duration=duration,
        attempts=attempts,
    )


def error_result(
    error: ErrorInfo,
    *,
    human_text: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    invocation_id: str | None = None,
    tool_name: str | None = None,
    duration: float | None = None,
    attempts: int = 1,
) -> ToolResult:
    return ToolResult(
        status=ResultStatus.ERROR,
        content=None,
        human_text=human_text,
        metadata=metadata or {},
        error=error,
        invocation_id=invocation_id,
        tool_name=tool_name,
        duration=duration,
        attempts=attempts,
    )


# ---------------------------------------------------------------------------
# Streaming extension
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamChunk:
    """One incremental piece of a streaming tool result."""

    payload: Any
    is_final: bool = False
    sequence: int = 0


class StreamingToolResult:
    """Extension type for tools that produce incremental output.

    Tools may return an async iterator of values; the runtime wraps it in this
    class. Non-streaming consumers use ``final()``; streaming consumers use
    ``chunks()``. This keeps streaming opt-in and non-breaking: the core
    ``ToolResult`` contract is unchanged.
    """

    def __init__(self, chunks_stream: AsyncIterable[Any]) -> None:
        self._stream = chunks_stream
        self._collected: list[Any] = []
        self._final: ToolResult | None = None

    async def chunks(self) -> AsyncIterator[StreamChunk]:
        """Yield :class:`StreamChunk` items in order."""
        sequence = 0
        async for payload in self._stream:
            self._collected.append(payload)
            yield StreamChunk(payload=payload, sequence=sequence)
            sequence += 1

    async def final(self) -> ToolResult:
        """Consume the stream and produce the terminal ToolResult."""
        if self._final is not None:
            return self._final
        async for _ in self.chunks():
            pass
        content = self._collected[0] if len(self._collected) == 1 else list(self._collected)
        self._final = success_result(content=content)
        return self._final


def normalize_content(value: Any) -> Any:
    """Coerce a tool return value into JSON-able content.

    Small, already-JSON values pass through. Non-JSON-able values (custom
    objects, sets, datetimes) are converted defensively; if conversion is
    impossible, the runtime surfaces an APPLICATION error instead of letting
    an arbitrary object cross the model boundary.
    """
    import datetime as _dt
    import enum as _enum
    import uuid as _uuid
    from pathlib import PurePath as _PurePath

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, _enum.Enum):
        return normalize_content(value.value)
    if isinstance(value, (list, tuple)):
        return [normalize_content(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): normalize_content(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(normalize_content(v) for v in value)  # determinism
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return value.isoformat()
    if isinstance(value, _dt.timedelta):
        return value.total_seconds()
    if isinstance(value, _uuid.UUID):
        return str(value)
    if isinstance(value, _PurePath):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "asdict"):
        try:
            return normalize_content(value.asdict())
        except Exception:
            pass
    if hasattr(value, "model_dump"):  # pydantic v2
        try:
            return normalize_content(value.model_dump(mode="json"))
        except Exception:
            pass
    if Sequence is not None and isinstance(value, Sequence):  # defensive
        return [normalize_content(v) for v in value]
    raise TypeError(
        f"tool returned non-serializable value of type {type(value).__name__}; "
        "return JSON-able data (or implement asdict()/model_dump())"
    )
