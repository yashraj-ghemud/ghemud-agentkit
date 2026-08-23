"""Interop layer tests — bridge logic without the optional dependency."""

from __future__ import annotations

import pytest

from ghemud_agentkit import InMemoryAuditSink, ToolRegistry, ToolRuntime, tool
from ghemud_agentkit.errors import InteroperabilityError
from ghemud_agentkit.interop.mcp import MCPBridge, MCPToolServer, require_mcp


@pytest.fixture()
def setup():
    registry = ToolRegistry()

    @tool(description="Add two integers", tags={"math"})
    def add(a: int, b: int) -> int:
        """Add a and b."""
        return a + b

    registry.register(add)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())
    return registry, runtime


async def test_bridge_tool_definitions_match_local_discovery(setup) -> None:
    registry, runtime = setup
    bridge = MCPBridge(registry, runtime)
    definitions = bridge.tool_definitions()

    assert len(definitions) == 1
    definition = definitions[0]
    assert definition["name"] == "add"
    # MCP inputSchema is byte-identical to the local discovery parameters
    local = registry.discovery_documents()[0]
    assert definition["inputSchema"] == local["parameters"]


async def test_bridge_calls_go_through_full_pipeline(setup) -> None:
    registry, runtime = setup
    bridge = MCPBridge(registry, runtime)
    outcome = await bridge.call_tool("add", {"a": 2, "b": 5})

    assert outcome["ok"] is True
    assert outcome["content"] == 7
    assert outcome["invocation_id"]
    # audited like any local call
    assert len(runtime.audit_sink.records) == 1


async def test_bridge_mcp_call_validated(setup) -> None:
    registry, runtime = setup
    bridge = MCPBridge(registry, runtime)
    outcome = await bridge.call_tool("add", {"a": "hack", "b": 1})
    assert outcome["ok"] is False
    assert outcome["error"]["kind"] == "validation"


async def test_bridge_mcp_call_policy_enforced(setup) -> None:
    from ghemud_agentkit import SideEffects, tool
    from ghemud_agentkit.tools.base import RiskLevel

    registry, runtime = setup

    @tool(
        capabilities={"process.exec"},
        side_effects=SideEffects(spawns_processes=True),
        risk_level=RiskLevel.CRITICAL,
    )
    def shell(command: str) -> str:  # pragma: no cover - must never run
        return "ran"

    registry.register(shell)
    bridge = MCPBridge(registry, runtime)
    outcome = await bridge.call_tool("shell", {"command": "id"})
    assert outcome["ok"] is False
    assert outcome["error"]["kind"] == "policy"
    # MCP clients get no privilege bypass


def test_require_mcp_raises_helpfully_without_dependency() -> None:
    try:
        import mcp  # noqa: F401

        pytest.skip("mcp is installed; the missing-dependency path can't be tested")
    except ImportError:
        pass
    with pytest.raises(InteroperabilityError, match="ghemud_agentkit\\[mcp\\]"):
        require_mcp()


def test_mcp_server_requires_dependency(setup) -> None:
    registry, runtime = setup
    try:
        import mcp  # noqa: F401

        pytest.skip("mcp is installed")
    except ImportError:
        pass
    with pytest.raises(InteroperabilityError):
        MCPToolServer(registry, runtime)
