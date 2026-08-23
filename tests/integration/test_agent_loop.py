"""Integration tests: agent loop + fake model + runtime end-to-end.

Requirement 14: no external provider is contacted, ever. The scripted fake
model drives the loop; determinism is asserted, not assumed.
"""

from __future__ import annotations

import asyncio

import pytest

from ghemud_agentkit import (
    AgentLoop,
    InMemoryAuditSink,
    InMemoryEventCollector,
    LoopConfig,
    ScriptedModel,
    StopReason,
    ToolRegistry,
    ToolRuntime,
    tool,
)
from ghemud_agentkit.models import (
    FinishReason,
    ModelResponse,
    UsageInfo,
    tool_call,
)
from ghemud_agentkit.tools.base import RiskLevel


@pytest.fixture()
def loop_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @tool(description="Add two integers", tags={"math"})
    def add(a: int, b: int) -> int:
        """Add a and b."""
        return a + b

    @tool(description="Multiply two integers", tags={"math"})
    def mul(a: int, b: int) -> int:
        """Multiply a and b."""
        return a * b

    @tool(
        description="Double a number (medium risk demo)",
        risk_level=RiskLevel.MEDIUM,
    )
    def double(x: int) -> int:
        """Double x."""
        return x * 2

    registry.register(add)
    registry.register(mul)
    registry.register(double)
    return registry


@pytest.fixture()
def loop_runtime(loop_registry) -> ToolRuntime:
    audit = InMemoryAuditSink()
    runtime = ToolRuntime(loop_registry, audit=audit)
    InMemoryEventCollector(runtime.events)
    return runtime


async def test_single_tool_call_then_final_answer(loop_runtime) -> None:
    model = ScriptedModel(
        [
            tool_call("add", {"a": 19, "b": 23}, call_id="c1"),
            ModelResponse(text="19 + 23 = 42"),
        ]
    )
    loop = AgentLoop(model, loop_runtime)
    result = await loop.run("what is 19+23?")

    assert result.succeeded
    assert result.final_text == "19 + 23 = 42"
    assert result.iterations == 2
    assert len(result.tool_results) == 1
    assert result.tool_results[0].content == 42


async def test_tool_surface_shown_to_model(loop_runtime) -> None:
    model = ScriptedModel([ModelResponse(text="done")])
    loop = AgentLoop(model, loop_runtime)
    await loop.run("hi")

    shown = model.tool_names_shown()
    assert set(shown) == {"add", "mul", "double"}
    # discovery docs are the model-facing shape
    doc = model.requests[0].tools[0]
    assert doc["name"] == "add"
    assert "parameters" in doc


async def test_tool_result_fed_back_to_model(loop_runtime) -> None:
    model = ScriptedModel(
        [
            tool_call("add", {"a": 1, "b": 1}, call_id="c1"),
            ModelResponse(text="final"),
        ]
    )
    loop = AgentLoop(model, loop_runtime)
    await loop.run("compute")

    import json

    second_request = model.requests[1]
    tool_messages = [m for m in second_request.messages if m.role.value == "tool"]
    assert len(tool_messages) == 1
    payload = json.loads(tool_messages[0].content)
    assert payload["content"] == 2
    assert payload["invocation_id"]


async def test_max_iterations_stop(loop_runtime) -> None:
    # model that always calls tools -> capped by max_iterations
    always_tools = ModelResponse(
        tool_calls=(tool_call("add", {"a": 1, "b": 1}, call_id="c"),),
        finish_reason=FinishReason.TOOL_CALLS,
    )
    model = ScriptedModel([always_tools] * 50, on_exhausted="repeat-last")
    loop = AgentLoop(model, loop_runtime, config=LoopConfig(max_iterations=5, time_limit=None))
    result = await loop.run("loop forever")

    assert result.stop_reason is StopReason.MAX_ITERATIONS
    assert result.iterations == 5


async def test_tool_call_budget_stops_loop(loop_runtime) -> None:
    always_tools = ModelResponse(
        tool_calls=(tool_call("add", {"a": 1, "b": 1}, call_id="c"),),
        finish_reason=FinishReason.TOOL_CALLS,
    )
    model = ScriptedModel([always_tools] * 50, on_exhausted="repeat-last")
    loop = AgentLoop(
        model,
        loop_runtime,
        config=LoopConfig(max_iterations=100, tool_call_limit=3, time_limit=None),
    )
    result = await loop.run("loop")
    assert result.stop_reason is StopReason.TOOL_CALL_BUDGET
    assert len(result.tool_results) == 3


async def test_cost_budget_stops_loop(loop_runtime) -> None:
    expensive = ModelResponse(
        tool_calls=(tool_call("add", {"a": 1, "b": 1}, call_id="c"),),
        finish_reason=FinishReason.TOOL_CALLS,
        usage=UsageInfo(cost=0.5),
    )
    model = ScriptedModel([expensive] * 100, on_exhausted="repeat-last")
    loop = AgentLoop(
        model,
        loop_runtime,
        config=LoopConfig(max_iterations=100, cost_limit=1.0, time_limit=None),
    )
    result = await loop.run("spend")
    assert result.stop_reason is StopReason.COST_BUDGET
    assert result.iterations == 2  # 0.5 per call, 1.0 limit


async def test_time_budget_stops_loop(loop_runtime) -> None:
    class SlowModel:
        @property
        def model_name(self) -> str:
            return "slow"

        async def complete(self, request):
            await asyncio.sleep(0.05)
            return ModelResponse(
                tool_calls=(tool_call("add", {"a": 1, "b": 1}, call_id="c"),),
                finish_reason=FinishReason.TOOL_CALLS,
            )

    loop = AgentLoop(
        SlowModel(),
        loop_runtime,
        config=LoopConfig(max_iterations=100, time_limit=0.12),
    )
    result = await loop.run("slow")
    assert result.stop_reason is StopReason.TIME_BUDGET


async def test_fatal_denial_stops_loop(loop_runtime) -> None:
    # double is MEDIUM risk: default policy requires approval, auto-denied
    model = ScriptedModel(
        [
            tool_call("double", {"x": 21}, call_id="c1"),
            ModelResponse(text="never reached"),
        ]
    )
    loop = AgentLoop(model, loop_runtime)
    result = await loop.run("double 21")

    assert result.stop_reason is StopReason.FATAL_DENIAL
    assert result.tool_results[0].error is not None


async def test_unknown_tool_becomes_model_visible_error(loop_runtime) -> None:
    model = ScriptedModel(
        [
            tool_call("hallucinated_tool", {}, call_id="c1"),
            ModelResponse(text="after correction"),
        ]
    )
    loop = AgentLoop(model, loop_runtime)
    result = await loop.run("call something")

    assert result.succeeded  # loop survived the hallucination
    first_result = result.tool_results[0]
    assert first_result.error is not None
    assert first_result.error.kind.value == "not_found"


async def test_parallel_tool_calls_execute_and_order_preserved(loop_runtime) -> None:
    import asyncio as aio

    registry = loop_runtime.registry

    @tool(description="Slow echo")
    async def slow_echo(value: str, delay: float = 0.05) -> str:  # pragma: no cover
        await aio.sleep(delay)
        return value

    registry.register(slow_echo)

    model = ScriptedModel(
        [
            ModelResponse(
                tool_calls=(
                    tool_call("slow_echo", {"value": "first", "delay": 0.08}, call_id="c1"),
                    tool_call("slow_echo", {"value": "second", "delay": 0.01}, call_id="c2"),
                ),
                finish_reason=FinishReason.TOOL_CALLS,
            ),
            ModelResponse(text="both done"),
        ]
    )
    loop = AgentLoop(model, loop_runtime, config=LoopConfig(max_iterations=5, time_limit=30.0))
    result = await loop.run("echo twice")

    assert result.succeeded
    assert [r.content for r in result.tool_results] == ["first", "second"]

    # tool result messages preserve the model's call order
    tool_msgs = [m for m in result.messages if m.role.value == "tool"]
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]


async def test_loop_cancellation(loop_runtime) -> None:
    class HangingModel:
        @property
        def model_name(self) -> str:
            return "hang"

        async def complete(self, request):
            await asyncio.sleep(10)

    loop = AgentLoop(HangingModel(), loop_runtime, config=LoopConfig(max_iterations=5))
    task = asyncio.create_task(loop.run("hang"))
    await asyncio.sleep(0.05)
    loop.cancel()
    result = await task
    assert result.stop_reason is StopReason.CANCELLED
    assert result.cancelled


async def test_model_error_stops_loop_cleanly(loop_runtime) -> None:
    class ExplodingModel:
        @property
        def model_name(self) -> str:
            return "boom"

        async def complete(self, request):
            raise RuntimeError("provider 500")

    loop = AgentLoop(ExplodingModel(), loop_runtime)
    result = await loop.run("anything")
    assert result.stop_reason is StopReason.MODEL_ERROR
    assert "provider 500" not in result.final_text


async def test_loop_config_requires_bounds() -> None:
    with pytest.raises(ValueError, match="unbounded"):
        LoopConfig(max_iterations=None, time_limit=None)


async def test_loop_conversation_replay_is_deterministic(loop_runtime) -> None:
    script = [
        tool_call("mul", {"a": 6, "b": 7}, call_id="c1"),
        ModelResponse(text="42 it is"),
    ]
    model_one = ScriptedModel(script)
    model_two = ScriptedModel(script)

    result_one = await AgentLoop(model_one, loop_runtime).run("6*7?")
    result_two = await AgentLoop(model_two, loop_runtime).run("6*7?")

    # Structural determinism: same roles, same tool results (invocation IDs
    # are intentionally unique per run for traceability, so compare content).
    assert [m.role for m in result_one.messages] == [m.role for m in result_two.messages]
    assert result_one.final_text == result_two.final_text
    assert [r.content for r in result_one.tool_results] == [
        r.content for r in result_two.tool_results
    ]
    import json as _json

    for m_one, m_two in zip(result_one.messages, result_two.messages, strict=True):
        if m_one.role.value == "tool":
            payload_one = _json.loads(m_one.content)
            payload_two = _json.loads(m_two.content)
            payload_one.pop("invocation_id", None)
            payload_two.pop("invocation_id", None)
            assert payload_one == payload_two


async def test_loop_audit_records_every_tool_call(loop_runtime) -> None:
    model = ScriptedModel(
        [
            tool_call("add", {"a": 1, "b": 2}, call_id="c1"),
            tool_call("mul", {"a": 3, "b": 4}, call_id="c2"),
            ModelResponse(text="done"),
        ]
    )
    loop = AgentLoop(model, loop_runtime)
    result = await loop.run("two calls")

    assert result.succeeded
    records = loop_runtime.audit_sink.records
    assert len(records) == 2
    assert {r.tool for r in records} == {"add", "mul"}
    ok, reason = loop_runtime.audit_sink.verify_chain()
    assert ok, reason
