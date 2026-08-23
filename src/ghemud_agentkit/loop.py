"""The agent loop: alternating model decisions and tool execution.

The loop is the only place where an autonomous system's *momentum* lives, so
it is built around one question: **what stops it?** Every termination
condition is explicit and testable:

* final response (model produced text with no tool calls) — ``COMPLETED``;
* iteration cap — ``MAX_ITERATIONS``;
* time budget — ``TIME_BUDGET``;
* cost budget — ``COST_BUDGET``;
* tool-call budget — ``TOOL_CALL_BUDGET``;
* fatal policy denial — ``FATAL_DENIAL`` (a denied capability is the agent
  being told "no" by the organization; continuing to grind is a waste of
  tokens and a denial-of-wallet risk);
* cancellation — ``CANCELLED``;
* model adapter failure — ``MODEL_ERROR``.

Budget checks happen *between* iterations (cheap, deterministic) and tool
calls are reserved *before* dispatch, so budget exhaustion prevents work
rather than merely reporting it afterwards. Budget exhaustion raises a
normalized stop — internal budget state is never leaked into the
conversation (engineering requirement 13).

Parallel tool calls: a model decision may contain several calls; they are
executed concurrently under the runtime's own concurrency limits when
``parallel_tool_calls=True`` (default). Ordering of the tool-result messages
follows the model's original call order regardless of completion order, so
conversations replay deterministically.
"""

from __future__ import annotations

import asyncio
import enum
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ghemud_agentkit.budgets import BudgetSet
from ghemud_agentkit.errors import BudgetExceededError
from ghemud_agentkit.events import EventBus, EventType
from ghemud_agentkit.models.base import (
    MessageRole,
    ModelClient,
    ModelMessage,
    ModelRequest,
    ModelResponse,
)
from ghemud_agentkit.results import FailureKind, ToolResult
from ghemud_agentkit.runtime import ToolRuntime

__all__ = ["AgentLoop", "LoopConfig", "LoopResult", "StopReason"]


class StopReason(enum.Enum):
    """Why the loop stopped."""

    COMPLETED = "completed"
    MAX_ITERATIONS = "max_iterations"
    TIME_BUDGET = "time_budget"
    COST_BUDGET = "cost_budget"
    TOOL_CALL_BUDGET = "tool_call_budget"
    FATAL_DENIAL = "fatal_denial"
    CANCELLED = "cancelled"
    MODEL_ERROR = "model_error"


@dataclass
class LoopConfig:
    """Loop bounds and behavior. At least one bound is *required*.

    An unbounded model-tool loop is a fork bomb with a friendly face;
    :meth:`__post_init__` rejects configurations with no iteration cap and
    no time limit unless ``explicitly_unbounded=True`` records that the
    operator understood and accepted the tradeoff.
    """

    max_iterations: int = 10
    time_limit: float | None = 60.0
    cost_limit: float | None = None
    tool_call_limit: int | None = None
    parallel_tool_calls: bool = True
    stop_on_fatal_denial: bool = True
    continue_on_unknown_tool: bool = True
    stop_on_tool_error: bool = False
    system_prompt: str | None = None
    model_temperature: float | None = None
    model_max_tokens: int | None = None
    explicitly_unbounded: bool = False

    def __post_init__(self) -> None:
        if self.max_iterations is not None and self.max_iterations < 1:
            raise ValueError("max_iterations must be >= 1 (or None with a bound via time/cost)")
        if (
            not self.explicitly_unbounded
            and self.time_limit is None
            and self.cost_limit is None
            and self.tool_call_limit is None
            and self.max_iterations is None
        ):
            raise ValueError(
                "refusing to run an unbounded loop: set max_iterations, "
                "time_limit, cost_limit, or tool_call_limit (or pass "
                "explicitly_unbounded=True to accept the risk)"
            )


@dataclass
class LoopResult:
    """Everything an application needs from one loop run."""

    stop_reason: StopReason
    iterations: int
    final_text: str = ""
    messages: tuple[ModelMessage, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()
    duration: float = 0.0
    cancelled: bool = False
    budget_report: Mapping[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.stop_reason is StopReason.COMPLETED

    def as_dict(self) -> dict[str, Any]:
        return {
            "stop_reason": self.stop_reason.value,
            "iterations": self.iterations,
            "final_text": self.final_text,
            "tool_results": [
                {
                    "tool": r.tool_name,
                    "status": r.status.value,
                    "error": r.error.as_dict() if r.error else None,
                }
                for r in self.tool_results
            ],
            "duration": round(self.duration, 6),
            "budgets": dict(self.budget_report),
        }


class AgentLoop:
    """Runs the model/tool alternation under budgets and cancellation.

    Parameters
    ----------
    model:
        Any :class:`ghemud_agentkit.models.base.ModelClient` — including the
        deterministic fakes, which is how all integration tests run.
    runtime:
        The :class:`ghemud_agentkit.runtime.ToolRuntime` that owns validation,
        policy, approvals, execution, and auditing.
    """

    def __init__(
        self,
        model: ModelClient,
        runtime: ToolRuntime,
        *,
        config: LoopConfig | None = None,
    ) -> None:
        self._model = model
        self._runtime = runtime
        self._config = config or LoopConfig()
        self._cancelled = asyncio.Event()

    @property
    def config(self) -> LoopConfig:
        return self._config

    def cancel(self) -> None:
        """Request cancellation; the loop stops at the next checkpoint."""
        self._cancelled.set()

    async def run(
        self,
        prompt: str | Sequence[ModelMessage],
        *,
        metadata: Any = None,
    ) -> LoopResult:
        """Run the loop to a stop condition.

        ``prompt`` is a user string or a pre-built message sequence (for
        multi-turn continuation). ``metadata`` is an
        :class:`ghemud_agentkit.runtime.InvocationMetadata` attached to every tool
        invocation the loop dispatches.
        """
        from ghemud_agentkit.runtime import InvocationMetadata

        meta: InvocationMetadata = metadata or InvocationMetadata()
        started = time.monotonic()
        budgets = BudgetSet.create(
            time_limit=self._config.time_limit,
            cost_limit=self._config.cost_limit,
            tool_call_limit=self._config.tool_call_limit,
        )
        events: EventBus = self._runtime.events

        messages: list[ModelMessage] = []
        if self._config.system_prompt:
            messages.append(ModelMessage.system(self._config.system_prompt))
        if isinstance(prompt, str):
            messages.append(ModelMessage.user(prompt))
        else:
            messages.extend(prompt)

        tool_results: list[ToolResult] = []
        iterations = 0
        usage_total = _UsageAccumulator()
        stop_reason: StopReason | None = None

        events.emit(
            EventType.LOOP_STARTED,
            data={
                "model": getattr(self._model, "model_name", "unknown"),
                "tools": len(self._runtime.registry.names())
                if hasattr(self._runtime.registry, "names")
                else None,
            },
        )

        while stop_reason is None:
            # ---- checkpoint: cancellation & budgets --------------------
            if self._cancelled.is_set():
                stop_reason = StopReason.CANCELLED
                break
            elapsed = time.monotonic() - started
            try:
                budgets.check_time(elapsed=elapsed)
            except BudgetExceededError:
                events.emit(EventType.BUDGET_EXHAUSTED, data={"budget": "time"})
                stop_reason = StopReason.TIME_BUDGET
                break
            if budgets.cost_budget is not None and budgets.cost_budget.exhausted:
                events.emit(EventType.BUDGET_EXHAUSTED, data={"budget": "cost"})
                stop_reason = StopReason.COST_BUDGET
                break
            if iterations >= (self._config.max_iterations or float("inf")):
                stop_reason = StopReason.MAX_ITERATIONS
                break

            # ---- model decision ---------------------------------------
            snapshot = self._snapshot_tools()
            request = ModelRequest(
                messages=tuple(messages),
                tools=tuple(snapshot),
                temperature=self._config.model_temperature,
                max_tokens=self._config.model_max_tokens,
            )
            events.emit(
                EventType.MODEL_REQUEST,
                data={"iteration": iterations + 1, "tool_count": len(snapshot)},
            )
            try:
                response = await self._complete_or_cancel(request)
            except asyncio.CancelledError:
                stop_reason = StopReason.CANCELLED
                break
            except Exception as exc:
                events.emit(
                    EventType.MODEL_RESPONSE,
                    data={"iteration": iterations + 1, "error": exc.__class__.__name__},
                )
                messages.append(ModelMessage.assistant(f"[model error: {exc.__class__.__name__}]"))
                stop_reason = StopReason.MODEL_ERROR
                break
            iterations += 1
            usage_total.add(response.usage)
            if budgets.cost_budget is not None:
                budgets.cost_budget.commit(response.usage.cost)
            events.emit(
                EventType.MODEL_RESPONSE,
                data={
                    "iteration": iterations,
                    "finish_reason": response.finish_reason.value,
                    "tool_calls": len(response.tool_calls),
                },
            )

            # ---- final answer? -----------------------------------------
            if not response.wants_tools:
                messages.append(ModelMessage.assistant(response.text))
                stop_reason = StopReason.COMPLETED
                break

            # ---- execute tool calls ------------------------------------
            messages.append(
                ModelMessage(
                    role=MessageRole.ASSISTANT,
                    content=response.text,
                    tool_calls=response.tool_calls,
                )
            )
            denied_fatal = False
            try:
                results = await self._dispatch_calls(
                    list(response.tool_calls), budgets, meta, tool_results
                )
            except BudgetExceededError:
                events.emit(EventType.BUDGET_EXHAUSTED, data={"budget": "tool_calls"})
                stop_reason = StopReason.TOOL_CALL_BUDGET
                break

            for call, result in zip(response.tool_calls, results, strict=True):
                messages.append(
                    ModelMessage.tool_result(
                        tool_name=call.name,
                        tool_call_id=call.id,
                        content=json.dumps(result.for_model()),
                    )
                )
                if (
                    result.error is not None
                    and result.error.kind in (FailureKind.POLICY, FailureKind.APPROVAL)
                    and self._config.stop_on_fatal_denial
                ):
                    # A policy denial OR an approval denial is the
                    # organization saying "no" — grinding on wastes tokens
                    # and retries the denial, which is itself an attack
                    # pattern (see security tests).
                    denied_fatal = True
                if (
                    result.error is not None
                    and result.error.kind is FailureKind.NOT_FOUND
                    and not self._config.continue_on_unknown_tool
                ):
                    stop_reason = StopReason.MODEL_ERROR
                    break
                if (
                    result.error is not None
                    and self._config.stop_on_tool_error
                    and result.error.kind in (FailureKind.APPLICATION, FailureKind.INTERNAL)
                ):
                    stop_reason = StopReason.MODEL_ERROR
                    break
            if stop_reason is not None:
                break
            if denied_fatal:
                stop_reason = StopReason.FATAL_DENIAL
                break

        duration = time.monotonic() - started
        final_text = next(
            (
                m.content
                for m in reversed(messages)
                if m.role is MessageRole.ASSISTANT and m.content and not m.tool_calls
            ),
            "",
        )
        assert stop_reason is not None  # loop invariant: exits only via assignment
        loop_result = LoopResult(
            stop_reason=stop_reason,
            iterations=iterations,
            final_text=final_text,
            messages=tuple(messages),
            tool_results=tuple(tool_results),
            duration=duration,
            cancelled=stop_reason is StopReason.CANCELLED,
            budget_report=budgets.as_dict(),
        )
        events.emit(
            EventType.LOOP_COMPLETED,
            data={
                "stop_reason": loop_result.stop_reason.value,
                "iterations": iterations,
                "duration": round(duration, 6),
                "tool_calls": len(tool_results),
            },
        )
        return loop_result

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _complete_or_cancel(self, request: ModelRequest) -> ModelResponse:
        """Await the model, but abandon the wait if cancellation is requested.

        A model call can hang for minutes; ``loop.cancel()`` must not wait
        for it. We race the call against the cancellation event and cancel the
        model task if the event wins — the provider adapter gets a clean
        CancelledError instead of being abandoned silently.
        """
        model_task = asyncio.create_task(self._model.complete(request))
        cancel_task = asyncio.create_task(self._cancelled.wait())
        try:
            done, _pending = await asyncio.wait(
                {model_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if cancel_task in done and not model_task.done():
                model_task.cancel()
                try:
                    await model_task
                except (asyncio.CancelledError, Exception):
                    pass
                raise asyncio.CancelledError()
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
            return model_task.result()
        finally:
            if not cancel_task.done():
                cancel_task.cancel()

    def _snapshot_tools(self) -> list[Mapping[str, Any]]:
        registry = self._runtime.registry
        if hasattr(registry, "snapshot"):
            documents = registry.snapshot().discovery_documents()
            return [dict(doc) for doc in documents]
        if hasattr(registry, "discovery_documents"):
            documents = registry.discovery_documents()
            return [dict(doc) for doc in documents]
        return []

    async def _dispatch_calls(
        self,
        calls: list[Any],
        budgets: BudgetSet,
        metadata: Any,
        collector: list[ToolResult],
    ) -> list[ToolResult]:
        """Execute one decision's tool calls (optionally in parallel).

        ``asyncio.gather`` preserves input order, so tool-result messages
        always follow the model's original call order regardless of
        completion order — conversations replay deterministically.
        """
        if not calls:
            return []
        if self._config.parallel_tool_calls and len(calls) > 1:
            tasks = [asyncio.create_task(self._run_one(call, budgets, metadata)) for call in calls]
            results: list[ToolResult] = list(await asyncio.gather(*tasks))
        else:
            results = [await self._run_one(call, budgets, metadata) for call in calls]
        collector.extend(results)
        return results

    async def _run_one(self, call: Any, budgets: BudgetSet, metadata: Any) -> ToolResult:
        budgets.reserve_tool_call()
        tool_result = await self._runtime.run(call.name, call.arguments, metadata=metadata)
        budgets.commit_tool_call(duration=tool_result.duration or 0.0)
        return tool_result


class _UsageAccumulator:
    def __init__(self) -> None:
        from ghemud_agentkit.models.base import UsageInfo

        self.total = UsageInfo()

    def add(self, usage: Any) -> None:
        if usage is not None:
            self.total = self.total + usage
