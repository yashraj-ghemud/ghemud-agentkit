# Testing Guide

Ghemud AgentKit's test suite runs with **zero network and zero external services** — the entire 230+ test suite, including agent loops, completes in seconds. This guide shows you how to test the same way.

## Levels

| Level | What it proves | Tools |
|---|---|---|
| Tool unit test | your function + generated schema | plain pytest |
| Runtime test | pipeline behavior per feature | `ToolRuntime` + fixtures |
| Loop integration | model ↔ tools orchestration | `ScriptedModel` |
| Security test | adversarial inputs fail closed | `tests/security/` patterns |

## 1. Testing tools directly

```python
def test_add():
    assert add.func(a=1, b=2) == 3           # the wrapped callable
    assert add.spec.args_schema["required"] == ["a", "b"]  # the declaration
```

## 2. Testing through the runtime

The runtime is the product — test through it, not around it:

```python
import pytest
from ghemud_agentkit import InMemoryAuditSink, InMemoryEventCollector, ToolRegistry, ToolRuntime

@pytest.fixture()
def runtime():
    registry = ToolRegistry()
    registry.register(my_tool)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())
    InMemoryEventCollector(runtime.events)   # stash for assertions
    return runtime

async def test_happy_path(runtime):
    result = await runtime.run("my_tool", {"x": 1})
    assert result.ok and result.content == ...

async def test_bad_args(runtime):
    result = await runtime.run("my_tool", {"x": "wrong-type"})
    assert result.error.kind.value == "validation"
```

The two-fixture pattern: `runtime` (default policy) for authorization behavior; a permissive policy runtime for testing non-policy paths.

### Asserting on events and audit

```python
collector = InMemoryEventCollector(runtime.events)
result = await runtime.run("add", {"a": 1, "b": 2})

events = collector.for_invocation(result.invocation_id)   # stable ID threading
assert [e.type.value for e in events] == [
    "invocation.requested", "invocation.validated", "invocation.authorized",
    "invocation.queued", "invocation.running", "invocation.succeeded",
]

ok, reason = runtime.audit_sink.verify_chain()             # tamper-evidence
assert ok, reason
```

## 3. Testing loops with ScriptedModel

```python
from ghemud_agentkit import AgentLoop, LoopConfig, ScriptedModel
from ghemud_agentkit.models import tool_call, text_response

model = ScriptedModel([
    tool_call("search", {"q": "agent runtimes"}),
    text_response("Based on the search results..."),
])
result = await AgentLoop(model, runtime).run("research agent runtimes")

assert result.succeeded
assert model.tool_names_shown() == ["search"]      # what the model was offered
payload = json.loads(model.requests[1].messages[-1].content)
assert payload["content"] == ...                    # what the model received back
```

A test that drives more iterations than scripted raises `RuntimeError` — a *test bug*, not a flake. Use `on_exhausted="repeat-last"` for open loops under budget caps.

### Budget and stop-condition tests

```python
always_calls = ModelResponse(tool_calls=(tool_call("add", {"a":1,"b":1}),),
                             finish_reason=FinishReason.TOOL_CALLS)
model = ScriptedModel([always_calls] * 100, on_exhausted="repeat-last")
result = await AgentLoop(model, runtime,
    config=LoopConfig(max_iterations=100, tool_call_limit=3)).run("loop")
assert result.stop_reason is StopReason.TOOL_CALL_BUDGET
```

## 4. Approvals in tests

```python
from ghemud_agentkit.approvals import ApprovalManager, StaticProvider
from ghemud_agentkit import ApprovalDecision
import time

approvals = ApprovalManager(StaticProvider(approved=True, decided_by="test"))
runtime = ToolRuntime(registry, approvals=approvals, audit=...)

# expiry: an approval decided 2 minutes ago with a 60s TTL is dead
class ExpiredProvider:
    async def decide(self, request):
        return ApprovalDecision(request_id=request.request_id, approved=True,
                                decided_by="t", decided_at=time.time()-120,
                                decision_ttl=60.0)
```

## 5. Security tests

Copy the `tests/security/` patterns — each is small and pointed:

```python
@pytest.mark.security
async def test_path_traversal_blocked(runtime, tmp_path):
    result = await runtime.run("fs.read_text", {"path": "../../etc/passwd"})
    assert result.error is not None
    assert "root:" not in str(result.content or "")
```

Mark yours with `@pytest.mark.security` so `pytest -m security` runs the adversarial suite as a CI gate.

## 6. Reproducibility helpers

- `InMemoryStateStore.snapshot()/restore()` — pin state, replay exactly.
- `TraceRecorder` — record a JSONL trace; `ghemud-agentkit trace file.jsonl` summarizes it.
- `RetryPolicy(jitter=False, base_delay=0.0)` — deterministic retry timing.

## Running the suite

```bash
pytest                       # everything
pytest -m security           # adversarial suite only
pytest tests/integration     # loop orchestration
```
