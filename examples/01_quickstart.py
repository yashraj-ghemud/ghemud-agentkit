"""Quick start: deterministic local tools (no model, no network).

Run:  python examples/01_quickstart.py
"""

import asyncio

from ghemud_agentkit import (
    InMemoryAuditSink,
    InMemoryEventCollector,
    ToolRegistry,
    ToolRuntime,
    tool,
)


@tool(
    description="Add two integers.",
    tags={"math"},
    examples=[],
)
def add(a: int, b: int) -> int:
    """Return the sum of a and b."""
    return a + b


@tool(
    description="Look up a word in a tiny dictionary.",
    tags={"reference"},
)
def lookup(word: str) -> str:
    """Look up a word."""
    dictionary = {"agent": "a thing that acts", "tool": "a capability"}
    return dictionary.get(word, f"no entry for {word!r}")


async def main() -> None:
    registry = ToolRegistry()
    registry.register(add)
    registry.register(lookup)

    audit = InMemoryAuditSink()
    runtime = ToolRuntime(registry, audit=audit)
    events = InMemoryEventCollector(runtime.events)

    # 1. Happy path: validated, authorized (safe risk), executed, audited.
    result = await runtime.run("add", {"a": 2, "b": 3})
    print("add(2, 3) =", result.content)

    # 2. Malformed model output is rejected like a bad HTTP request.
    result = await runtime.run("add", {"a": "two", "b": 3})
    print("bad args ->", result.error.kind.value, "|", result.error.message[:60])

    # 3. Every invocation is in the tamper-evident audit chain.
    ok, reason = audit.verify_chain()
    print("audit chain:", "OK" if ok else f"BROKEN: {reason}")

    # 4. Every step emitted a structured event with a stable invocation ID.
    for event in events.events:
        print(f"  event {event.type.value:<28} invocation={event.invocation_id}")

    await runtime.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
