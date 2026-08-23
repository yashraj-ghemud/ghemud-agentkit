# Provider Adapters

Ghemud AgentKit's loop depends on exactly one model capability: given the conversation and tool surface, produce a decision (text, tool calls, or both). Everything provider-specific lives in adapters. Core types never leak.

## The contract

```python
from ghemud_agentkit.models import ModelClient, ModelRequest, ModelResponse

class MyModel:
    @property
    def model_name(self) -> str: ...

    async def complete(self, request: ModelRequest) -> ModelResponse: ...
```

`ModelRequest` — neutral messages (system/user/assistant/tool), discovery documents (byte-identical to local schemas), sampling knobs.
`ModelResponse` — text, `ModelToolCall` tuple, finish reason, `UsageInfo` (tokens + cost), optional `raw` payload the core never reads.

Adapter rules:

- translate wire formats in the adapter, never in core;
- preserve provider tool-call IDs (the loop echoes them in tool-result messages);
- parse argument JSON defensively: malformed JSON becomes an empty-argument call that *fails validation downstream* — not an exception in the loop;
- map unknown finish reasons to `STOP` with a logged warning;
- report `UsageInfo.cost` if you want cost budgets to work;
- raise `ModelError` for provider failures (the loop stops with `MODEL_ERROR`, retrying model calls is the adapter's/app's decision).

## Deterministic fakes (no network, ever)

```python
from ghemud_agentkit.models import ScriptedModel, StaticModel, FlakyModel, tool_call, text_response

model = ScriptedModel([
    tool_call("add", {"a": 1, "b": 2}),         # decision 1: call a tool
    text_response("The answer is 3."),           # decision 2: final answer
])
result = await AgentLoop(model, runtime).run("add 1 and 2")

model.requests               # every request, recorded — assert on what the model saw
model.tool_names_shown()     # discovery surface per call
```

- `StaticModel` — always the same response; the infinite-tool-loop stress dummy for budget tests.
- `FlakyModel` — fails N times then succeeds; adapter-retry tests.
- `ScriptedModel(on_exhausted="repeat-last")` — open-ended loops under budget caps.

Determinism guarantee: no clocks, no randomness, no I/O. The same script yields byte-identical request logs across runs.

## OpenAI adapter (optional extra)

```bash
pip install "ghemud-agentkit[openai]"
```

```python
from ghemud_agentkit.models.openai_adapter import OpenAIModelClient

model = OpenAIModelClient(
    model="gpt-4o-mini",
    api_key=...,                      # or OPENAI_API_KEY env
    cost_per_1k_input=0.00015,        # enables cost budgets
    cost_per_1k_output=0.0006,
)
loop = AgentLoop(model, runtime, config=LoopConfig(cost_limit=0.10))
```

Importing the module works without `openai` installed; constructing the client raises `InteroperabilityError` naming the extra (`pip install "ghemud-agentkit[openai]"`) — optional dependencies stay optional.

The adapter passes each tool's discovery document as the OpenAI function definition verbatim. Discovery and enforcement cannot drift because there is one schema document, one source.

## Writing your own adapter (Anthropic-style sketch)

```python
class AnthropicModel:
    def __init__(self, client): self._client = client

    @property
    def model_name(self): return "claude-sonnet"

    async def complete(self, request):
        # 1. map ModelMessage[] -> provider format (assistant tool_calls
        #    become provider tool_use blocks; tool results become tool_result)
        # 2. map discovery documents -> provider tool definitions verbatim
        # 3. call the provider, catch its errors as ModelError
        # 4. map the response back: tool_use blocks -> ModelToolCall(id, name, args)
        # 5. report UsageInfo with cost if available
        ...
```

Test it with the same loop/budget tests the fake models run — if your adapter passes `ScriptedModel`-shaped assertions, it will behave under the loop.

## MCP interoperability (optional extra)

```bash
pip install "ghemud-agentkit[mcp]"
```

```python
from ghemud_agentkit.interop.mcp import MCPToolServer

server = MCPToolServer(registry, runtime)   # MCP definitions == local schemas
await server.run_stdio()
```

MCP-originated calls go through the same runtime pipeline — validation, policy, approvals, budgets, audit. Remote clients get no privilege bypass. `MCPBridge` (transport-free) is testable without the `mcp` package.
