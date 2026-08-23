"""Agent loop with a scripted (deterministic) model — no API key needed.

Run:  python examples/02_agent_loop.py
"""

import asyncio

from ghemud_agentkit import (
    AgentLoop,
    InMemoryAuditSink,
    LoopConfig,
    ScriptedModel,
    ToolRegistry,
    ToolRuntime,
    tool,
)
from ghemud_agentkit.models import text_response, tool_call


@tool(description="Add two integers.")
def add(a: int, b: int) -> int:
    """Add a and b."""
    return a + b


@tool(description="Multiply two integers.")
def mul(a: int, b: int) -> int:
    """Multiply a and b."""
    return a * b


async def main() -> None:
    registry = ToolRegistry()
    registry.register(add)
    registry.register(mul)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())

    # The scripted model plays both sides of a realistic conversation:
    # first it chains two tool calls, then it answers using the results.
    model = ScriptedModel(
        [
            tool_call("add", {"a": 1900, "b": 40}, call_id="call-1"),
            tool_call("mul", {"a": 6, "b": 7}, call_id="call-2"),
            text_response("1900 + 40 = 1940 and 6 * 7 = 42."),
        ]
    )

    loop = AgentLoop(
        model,
        runtime,
        config=LoopConfig(
            max_iterations=5,  # model round-trips
            time_limit=10.0,  # wall clock
            parallel_tool_calls=True,  # both calls run concurrently
        ),
    )
    result = await loop.run("compute 1900+40 and 6*7")

    print("stop reason:", result.stop_reason.value)
    print("iterations: ", result.iterations)
    print("final text: ", result.final_text)
    print("tool calls: ", [r.tool_name for r in result.tool_results])

    # Budgets are reported so operators can tune limits.
    print("budgets:    ", dict(result.budget_report["tool_calls"] or {}))


if __name__ == "__main__":
    asyncio.run(main())
