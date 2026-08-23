# Agent Loop Tutorial

The loop is where an autonomous system's *momentum* lives. Ghemud AgentKit's loop is built around one question: **what stops it?** This tutorial walks through the alternation of model decisions and tool execution, and every stop condition.

## Minimal loop

```python
import asyncio
from ghemud_agentkit import AgentLoop, LoopConfig, ScriptedModel, ToolRegistry, ToolRuntime, tool

@tool(description="Add two integers.")
def add(a: int, b: int) -> int:
    return a + b

registry = ToolRegistry()
registry.register(add)
runtime = ToolRuntime(registry)

model = ScriptedModel([
    # 1st decision: call a tool
    __import__("ghemud_agentkit.models", fromlist=["tool_call"]).tool_call("add", {"a": 19, "b": 23}),
    # 2nd decision: final answer using the tool result
    __import__("ghemud_agentkit.models", fromlist=["text_response"]).text_response("19 + 23 = 42"),
])

loop = AgentLoop(model, runtime, config=LoopConfig(max_iterations=5, time_limit=10.0))
result = asyncio.run(loop.run("what is 19+23?"))
print(result.final_text)     # "19 + 23 = 42"
print(result.stop_reason)    # StopReason.COMPLETED
```

## What the model sees

Each iteration, the loop takes a **registry snapshot** (immutable view — tools registered mid-flight cannot change the surface under a running decision) and sends discovery documents: name, description, JSON Schema, examples. That document is byte-identical to what validation enforces and what the MCP adapter exposes — one source of truth (`ToolSpec.digest()` proves it).

## What flows back

Tool results are fed to the model as `tool` role messages containing the **model-safe projection** (`ToolResult.for_model()`): status, redacted content, sanitized error info. When a tool fails, the model sees a structured error — and can often self-correct:

```python
model = ScriptedModel([
    tool_call("hallucinated_tool", {}),          # model invents a tool name
    text_response("let me use a real tool"),     # it sees the error and recovers
])
```

Unknown tools are model-visible `not_found` errors, not loop crashes (`continue_on_unknown_tool=True` default).

## Parallel tool calls

A decision may contain several calls. With `parallel_tool_calls=True` (default) they run concurrently — bounded by the runtime's per-tool and global concurrency limits — while the tool-result messages keep the model's original call order, so conversations replay deterministically.

## Stop conditions (all of them)

| StopReason | Trigger |
|---|---|
| `COMPLETED` | model produced text with no tool calls |
| `MAX_ITERATIONS` | iteration cap reached |
| `TIME_BUDGET` | wall-clock limit exceeded |
| `COST_BUDGET` | accumulated model usage cost exceeded |
| `TOOL_CALL_BUDGET` | tool-call count exceeded |
| `FATAL_DENIAL` | policy or approval denied a call (`stop_on_fatal_denial=True`) |
| `CANCELLED` | `loop.cancel()` was called |
| `MODEL_ERROR` | provider adapter raised |

```python
config = LoopConfig(
    max_iterations=10,       # at least one bound is REQUIRED
    time_limit=60.0,
    cost_limit=1.50,         # $ — requires adapters that report usage
    tool_call_limit=25,
    stop_on_fatal_denial=True,     # a denied capability ends the loop
    continue_on_unknown_tool=True, # model sees the error and self-corrects
    system_prompt="You are a careful research assistant.",
)
```

An unbounded model-tool loop is a fork bomb with a friendly face — `LoopConfig` refuses to start without at least one bound unless you pass `explicitly_unbounded=True` and accept the tradeoff.

### Why fatal denials stop the loop

A denial is the organization saying "no". Letting the agent keep grinding wastes tokens and — worse — turns every subsequent attempt into a retry of the denied action, which is itself an attack pattern (see `tests/security/`). Flip the flag off only if your policy composes allows at a finer grain.

## Cancellation

```python
task = asyncio.create_task(loop.run(prompt))
await asyncio.sleep(0.1)
loop.cancel()                 # checked between iterations AND races model calls
result = await task
assert result.cancelled
```

Cancellation is responsive even while a model call hangs: the loop races the model call against its cancellation event and cancels the losing task cleanly.

## Budget mechanics

Budgets are **reserved before dispatch, committed after**:

- reservation failure prevents the tool call from starting (not merely reported),
- a failed dispatch releases its reservation (retry storms don't eat budget on work that never ran),
- budget state never leaks into error messages shown to the model.

The loop accounts **model usage** (cost) and **tool calls** itself; per-invocation runtime budgets (`ToolRuntime(budgets=...)`) compose independently.

## Deterministic testing

The whole loop runs against `ScriptedModel` — recorded requests let you assert exactly what the model was shown:

```python
model = ScriptedModel([...])
result = await loop.run("...")

assert model.tool_names_shown() == ["add", "mul"]        # discovery surface
assert model.requests[1].messages[-1].role.value == "tool"  # result fed back
```

See [the testing guide](testing.md) for the full workflow.
