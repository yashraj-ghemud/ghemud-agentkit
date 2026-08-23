"""Optional OpenAI adapter — provider logic stays out of the core runtime.

Importing this module succeeds even without ``openai`` installed (core must
never require optional extras — engineering requirement 16); constructing
:class:`OpenAIModelClient` without the dependency raises a helpful
:class:`InteroperabilityError` naming the extra to install.

Mapping rules (documented so behavior is predictable):

* ``ModelRequest.tools`` — discovery documents become OpenAI
  ``tools=[{"type": "function", ...}]`` definitions verbatim; the same
  schema document is what the local runtime validates against, so discovery
  and enforcement cannot drift.
* ``ModelResponse.tool_calls`` — provider IDs are preserved so the loop can
  echo them back in tool result messages; argument JSON is parsed
  defensively: malformed JSON becomes an empty-argument call that *fails
  validation downstream* rather than crashing the loop here.
* Unknown finish reasons map to ``FinishReason.STOP`` with a logged warning
  — an unrecognized enum value must not become an exception in the loop.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ghemud_agentkit.errors import InteroperabilityError
from ghemud_agentkit.models.base import ModelMessage, ModelRequest, ModelResponse

__all__ = ["OpenAIModelClient"]

logger = logging.getLogger("ghemud_agentkit.models.openai")


def _require_openai() -> Any:
    try:
        import openai

        return openai
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise InteroperabilityError(
            "the openai package is required for OpenAIModelClient; "
            'install it with: pip install "ghemud_agentkit[openai]"',
            missing_dependency="openai",
        ) from exc


class OpenAIModelClient:
    """Adapter mapping the neutral model contract onto OpenAI chat completions."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        client: Any = None,
        cost_per_1k_input: float = 0.0,
        cost_per_1k_output: float = 0.0,
    ) -> None:
        openai_module = _require_openai()
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._cost_in = cost_per_1k_input
        self._cost_out = cost_per_1k_output
        if client is not None:
            self._client = client
        else:  # pragma: no cover - requires network credentials
            self._client = openai_module.AsyncOpenAI(api_key=api_key, base_url=base_url)

    @property
    def model_name(self) -> str:
        return self._model

    async def complete(self, request: ModelRequest) -> ModelResponse:
        from ghemud_agentkit.models.base import (
            FinishReason,
            ModelResponse,
            ModelToolCall,
            UsageInfo,
        )

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [self._message_out(m) for m in request.messages],
        }
        if request.tools:
            payload["tools"] = [
                {"type": "function", "function": dict(doc)} for doc in request.tools
            ]
        temperature = request.temperature if request.temperature is not None else self._temperature
        if temperature is not None:
            payload["temperature"] = temperature
        max_tokens = request.max_tokens if request.max_tokens is not None else self._max_tokens
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        completion = await self._client.chat.completions.create(**payload)
        choice = completion.choices[0]
        message = choice.message

        tool_calls: tuple[ModelToolCall, ...] = ()
        for call in message.tool_calls or ():
            arguments: dict[str, Any]
            try:
                parsed = json.loads(call.function.arguments or "{}")
                arguments = parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                logger.warning(
                    "tool call %s returned malformed argument JSON; "
                    "yielding invalid-args call for schema validation to reject",
                    call.id,
                )
                arguments = {"__malformed__": call.function.arguments[:200]}
            tool_calls += (ModelToolCall(id=call.id, name=call.function.name, arguments=arguments),)

        usage = UsageInfo()
        if completion.usage is not None:
            usage = UsageInfo(
                input_tokens=completion.usage.prompt_tokens or 0,
                output_tokens=completion.usage.completion_tokens or 0,
                total_tokens=completion.usage.total_tokens or 0,
                cost=(
                    (completion.usage.prompt_tokens or 0) / 1000 * self._cost_in
                    + (completion.usage.completion_tokens or 0) / 1000 * self._cost_out
                ),
            )

        finish_map = {
            "stop": FinishReason.STOP,
            "tool_calls": FinishReason.TOOL_CALLS,
            "length": FinishReason.LENGTH,
            "content_filter": FinishReason.CONTENT_FILTER,
        }
        finish = finish_map.get(choice.finish_reason or "stop", FinishReason.STOP)
        if choice.finish_reason and choice.finish_reason not in finish_map:
            logger.warning("unrecognized finish_reason %r treated as STOP", choice.finish_reason)

        return ModelResponse(
            text=message.content or "",
            tool_calls=tool_calls,
            finish_reason=finish,
            usage=usage,
            raw=completion,
        )

    @staticmethod
    def _message_out(message: ModelMessage) -> dict[str, Any]:
        role = message.role.value
        if role == "tool":
            return {
                "role": "tool",
                "tool_call_id": message.tool_call_id or "",
                "content": message.content,
            }
        return {"role": role, "content": message.content}
