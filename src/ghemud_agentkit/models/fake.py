"""Deterministic fake models for tests — no network, no flakiness.

Testing an agent loop against a real provider is testing two things at once
(your code and somebody else's uptime). These fakes test only your code:

* :class:`ScriptedModel` replays a fixed sequence of responses, recording
  every request — assert on exactly what the model was shown (the tool
  surface, the conversation, the tool results it received).
* :class:`StaticModel` always answers the same way — the "infinite
  tool-call loop" stress dummy for budget tests.

Determinism guarantee: no clocks, no randomness, no I/O. The same script
yields byte-identical request logs across runs, which is what makes
"reproduce this incident" a test case.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ghemud_agentkit.models.base import (
    FinishReason,
    ModelRequest,
    ModelResponse,
    ModelToolCall,
    UsageInfo,
)

__all__ = ["ScriptedModel", "StaticModel", "text_response", "tool_call"]


def tool_call(name: str, arguments: Mapping[str, Any], call_id: str = "call-1") -> ModelToolCall:
    """Shorthand for building script entries."""
    return ModelToolCall(id=call_id, name=name, arguments=dict(arguments))


def text_response(text: str, *, finish: FinishReason = FinishReason.STOP) -> ModelResponse:
    return ModelResponse(text=text, finish_reason=finish)


class ScriptedModel:
    """Replays scripted responses in order and records all requests.

    Parameters
    ----------
    responses:
        Sequence of :class:`ModelResponse`, callables taking the recorded
        request and returning one, or the shorthands :func:`tool_call` /
        :func:`text_response` (single entries are promoted automatically).
    on_exhausted:
        What to do when the script runs out: ``"error"`` (default) raises
        :class:`RuntimeError` — a test that drives more iterations than
        scripted has a bug — or ``"repeat-last"``.
    usage_per_call:
        Usage to report for every call (for cost-budget tests).
    """

    def __init__(
        self,
        responses: list[Any],
        *,
        model_name: str = "scripted-fake",
        on_exhausted: str = "error",
        usage_per_call: UsageInfo | None = None,
    ) -> None:
        self._responses = list(responses)
        self._position = 0
        self._model_name = model_name
        self._on_exhausted = on_exhausted
        self._usage_per_call = usage_per_call or UsageInfo()
        self.requests: list[ModelRequest] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def calls_made(self) -> int:
        return len(self.requests)

    def add_response(self, response: Any) -> None:
        """Append a response to the script (useful for adaptive tests)."""
        self._responses.append(response)

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if self._position >= len(self._responses):
            if self._on_exhausted == "repeat-last" and self._responses:
                item = self._responses[-1]
            else:
                raise RuntimeError(
                    f"ScriptedModel exhausted after {self._position} responses; "
                    "the code under test made more model calls than scripted"
                )
        else:
            item = self._responses[self._position]
        self._position += 1

        if isinstance(item, ModelToolCall):
            item = ModelResponse(tool_calls=(item,), finish_reason=FinishReason.TOOL_CALLS)
        if callable(item) and not isinstance(item, ModelResponse):
            item = item(request)
        if isinstance(item, ModelToolCall):
            item = ModelResponse(tool_calls=(item,), finish_reason=FinishReason.TOOL_CALLS)
        if isinstance(item, str):
            item = ModelResponse(text=item)
        if not isinstance(item, ModelResponse):
            raise TypeError(
                f"script entry must be ModelResponse/ModelToolCall/callable/str, got {type(item)!r}"
            )
        # Prefer the scripted response's own usage; fall back to the
        # model-wide usage_per_call (for cost-budget tests).
        usage = item.usage if item.usage != UsageInfo() else self._usage_per_call
        return ModelResponse(
            text=item.text,
            tool_calls=item.tool_calls,
            finish_reason=item.finish_reason,
            usage=usage,
            raw=item.raw,
        )

    # -- inspection helpers for assertions ------------------------------

    def tool_names_shown(self, call_index: int = -1) -> list[str]:
        """Tool names in the discovery surface of a recorded request."""
        request = self.requests[call_index]
        return [doc["name"] for doc in request.tools]

    def last_user_content(self) -> str:
        for message in reversed(self.requests[-1].messages):
            if message.role.value == "user":
                return message.content
        return ""


class StaticModel:
    """Always returns the same response — loop/budget stress dummy."""

    def __init__(self, response: ModelResponse, *, model_name: str = "static-fake") -> None:
        self._response = response
        self._model_name = model_name
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        return self._response


class FlakyModel:
    """Fails N times with ModelError, then succeeds — adapter retry tests."""

    def __init__(self, response: ModelResponse, failures: int, error: Exception | None = None):
        self._response = response
        self._failures_remaining = failures
        self._error = error or RuntimeError("simulated provider outage")
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "flaky-fake"

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        if self._failures_remaining > 0:
            self._failures_remaining -= 1
            raise self._error
        return self._response
