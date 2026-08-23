"""Model provider abstraction — the minimal decision interface.

Ghemud AgentKit's loop needs exactly one capability from a model: given the
conversation and the available tools, produce a *decision* consisting of
text, tool calls, or both. That is the entire contract. Everything
provider-specific — message formats, tool-call ID shapes, streaming APIs,
token accounting quirks — lives in adapters, never in the core.

Why this matters structurally: provider types that leak into core APIs make
the runtime untestable without network access and unportable across vendors.
The :class:`ModelClient` protocol keeps the boundary load-bearing
(engineering requirements 14 & 15): the loop, budgets, and tracing are fully
exercisable against :class:`ghemud_agentkit.models.fake.ScriptedModel`.

All model-produced fields are **untrusted input** downstream. The loop
validates tool names against the registry and arguments against schemas
before anything executes — a model "deciding" to call a nonexistent tool or
a policy-denied capability produces a normalized error result, never an
exception in your server (engineering requirement 2).
"""

from __future__ import annotations

import enum
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ghemud_agentkit.schema.redaction import redact_value

__all__ = [
    "FinishReason",
    "MessageRole",
    "ModelClient",
    "ModelError",
    "ModelMessage",
    "ModelRequest",
    "ModelResponse",
    "ModelToolCall",
    "UsageInfo",
]


class MessageRole(enum.Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True)
class ModelMessage:
    """One conversation message in provider-neutral form.

    ``tool_calls`` is set on assistant messages that requested tools, so the
    conversation replay keeps the decision context (most providers require
    echoing the assistant's tool-call message before tool results).
    """

    role: MessageRole
    content: str = ""
    name: str | None = None  # tool name for role=TOOL
    tool_call_id: str | None = None
    tool_calls: tuple[ModelToolCall, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @staticmethod
    def system(content: str) -> ModelMessage:
        return ModelMessage(role=MessageRole.SYSTEM, content=content)

    @staticmethod
    def user(content: str) -> ModelMessage:
        return ModelMessage(role=MessageRole.USER, content=content)

    @staticmethod
    def assistant(content: str) -> ModelMessage:
        return ModelMessage(role=MessageRole.ASSISTANT, content=content)

    @staticmethod
    def tool_result(tool_name: str, tool_call_id: str, content: str) -> ModelMessage:
        return ModelMessage(
            role=MessageRole.TOOL,
            content=content,
            name=tool_name,
            tool_call_id=tool_call_id,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "role": self.role.value,
            "content": self.content,
            "name": self.name,
            "tool_call_id": self.tool_call_id,
            "tool_calls": [call.as_dict() for call in self.tool_calls],
        }


@dataclass(frozen=True)
class ModelToolCall:
    """A model-requested tool call — **untrusted until validated by the runtime**.

    ``arguments`` is deliberately ``dict``-typed: whatever the model produced
    is preserved verbatim so the schema validator can reject the *actual*
    payload rather than a coerced approximation of it.
    """

    id: str
    name: str
    arguments: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "arguments": redact_value(dict(self.arguments)),
        }


@dataclass(frozen=True)
class UsageInfo:
    """Token/cost accounting reported by the provider (best-effort)."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0

    def __add__(self, other: UsageInfo) -> UsageInfo:
        return UsageInfo(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cost=self.cost + other.cost,
        )


class FinishReason(enum.Enum):
    STOP = "stop"  # model produced final text
    TOOL_CALLS = "tool_calls"  # model requested tool execution
    LENGTH = "length"  # ran out of token budget
    CONTENT_FILTER = "content_filter"
    ERROR = "error"


@dataclass(frozen=True)
class ModelRequest:
    """What the loop sends to a model each iteration."""

    messages: tuple[ModelMessage, ...]
    tools: tuple[Mapping[str, Any], ...] = ()  # discovery documents
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "messages": [m.as_dict() for m in self.messages],
            "tools": [dict(t) for t in self.tools],
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }


@dataclass(frozen=True)
class ModelResponse:
    """A provider-neutral model decision."""

    text: str = ""
    tool_calls: tuple[ModelToolCall, ...] = ()
    finish_reason: FinishReason = FinishReason.STOP
    usage: UsageInfo = field(default_factory=UsageInfo)
    raw: Any = None  # adapter-specific original, never read by core

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


class ModelError(Exception):
    """Raised by adapters for provider failures (rate limits, auth, network).

    The loop translates these into a terminal MODEL_ERROR stop rather than
    retrying blindly — retry policy for *model* calls belongs to the adapter
    or the application, not the loop (the loop's budgets still apply).
    """


@runtime_checkable
class ModelClient(Protocol):
    """The complete model contract the agent loop depends on."""

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Produce one decision for the given conversation + tool surface."""
        ...

    @property
    def model_name(self) -> str:
        """Identifier used in tracing/budget accounting."""
        ...
