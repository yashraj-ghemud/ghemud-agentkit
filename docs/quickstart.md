# Quick Start

Five minutes, zero dependencies, zero network. Ghemud AgentKit's core value — the runtime boundary — works entirely offline.

## Install

```bash
pip install ghemud-agentkit
```

## Your first tool

```python
from ghemud_agentkit import ToolRegistry, ToolRuntime, tool

@tool(description="Add two integers.")
def add(a: int, b: int) -> int:
    """Return the sum of a and b."""
    return a + b

registry = ToolRegistry()
registry.register(add)
runtime = ToolRuntime(registry)

result = await runtime.run("add", {"a": 2, "b": 3})
assert result.content == 5
```

What just happened — the full pipeline ran:

```
lookup → validate (schema + size limits) → authorize (policy)
       → reserve (rate/slots/budget) → execute (timeout, retries)
       → normalize → audit (hash-chained)
```

Every step emitted a structured event under one stable invocation ID, and an audit record landed in the (in-memory) tamper-evident chain.

## Sync entry point (no asyncio in your app)

```python
result = runtime.run_sync("add", {"a": 2, "b": 3})
```

`run_sync` spawns a private event loop per call; call it from sync code only (inside an async context use `await runtime.run(...)`).

## Malformed input is rejected, not crashed on

Model output is untrusted. Bad arguments become normalized error results:

```python
result = await runtime.run("add", {"a": "two", "b": 3})
assert not result.ok
assert result.error.kind.value == "validation"   # FailureKind.VALIDATION
```

## Risk tiers gate execution by default

```python
from ghemud_agentkit import SideEffects
from ghemud_agentkit.tools.base import RiskLevel

@tool(
    description="Write a file to disk.",
    capabilities={"filesystem.write"},            # implied by side_effects too
    side_effects=SideEffects(writes_fs=True),
    risk_level=RiskLevel.MEDIUM,                  # → requires human approval
)
def write_note(path: str, content: str) -> str:
    ...

registry.register(write_note)
result = await runtime.run("write_note", {"path": "x.txt", "content": "hi"})
assert result.error.kind.value == "approval"      # auto-denied: no human attached
```

The default policy: **safe/low → allow · medium → approval required · high/critical → deny unless an explicit rule allows**. Non-interactive runtimes auto-deny approval requests — silence is not consent.

## Preview without executing

```python
runtime.dry_run("write_note", {"path": "x.txt", "content": "hi"})
# {'valid': True, 'decision': {'effect': 'approval_required', ...}, ...}
```

## The CLI

```bash
ghemud-agentkit list                      # table of tools, risk levels, capabilities
ghemud-agentkit inspect math.eval         # full declaration + JSON Schema
ghemud-agentkit run math.eval --args '{"expression": "2**10"}'
ghemud-agentkit run math.eval --args '...' --dry-run   # validate + authorize only
ghemud-agentkit validate-policy policy.json
ghemud-agentkit doctor                    # environment check
```

`ghemud-agentkit run` always applies the full pipeline — there is no bypass flag.

## Sync and async tools

```python
@tool(description="Fetch a page.")
async def fetch(url: str) -> str:      # awaited inline by the runtime
    ...

@tool(description="Crunch numbers.")   # offloaded to a bounded worker pool
def crunch(n: int) -> int:
    ...
```

## Injected context (cancellation, state, deadlines)

```python
from ghemud_agentkit import ToolContext

@tool(description="Process items with cooperative cancellation.")
def process(ctx: ToolContext, items: list[str]) -> dict:
    done = 0
    for item in items:
        ctx.cancellation.raise_if_cancelled()      # cooperative cancel point
        ctx.state.set(f"last:{item}", True)        # invocation-scoped state
        done += 1
    return {"processed": done, "timeout_left": ctx.remaining_timeout()}
```

The `ctx` parameter is runtime-injected and excluded from the model-visible schema.

## Next

- [Agent loop tutorial](agent-loop.md) — model ↔ tools alternation with budgets
- [Security model](security.md) — trust boundaries (read before production)
- [Permission policies](policies.md) — rules, tiers, composition
- [Provider adapters](providers.md) — fake models, OpenAI, writing your own
- [Testing guide](testing.md) — deterministic agent tests, zero network
