"""Shared fixtures for the Ghemud AgentKit test suite."""

from __future__ import annotations

import pytest

from ghemud_agentkit import (
    InMemoryAuditSink,
    InMemoryEventCollector,
    SideEffects,
    ToolRegistry,
    ToolRuntime,
    tool,
)
from ghemud_agentkit.tools.base import RiskLevel


@pytest.fixture()
def math_registry() -> ToolRegistry:
    """Registry with a few deterministic tools covering risk levels."""
    registry = ToolRegistry()

    @tool(description="Add two integers", tags={"math", "demo"})
    def add(a: int, b: int) -> int:
        """Add a and b."""
        return a + b

    @tool(description="Multiply two numbers", tags={"math"})
    async def mul(a: float, b: float) -> float:
        """Multiply a and b."""
        return a * b

    @tool(
        description="Write a note to disk (demo of a risky tool)",
        capabilities={"filesystem.write"},
        side_effects=SideEffects(writes_fs=True),
        risk_level=RiskLevel.MEDIUM,
    )
    def write_note(path: str, content: str) -> str:
        return f"wrote {path}"

    @tool(
        description="Execute a shell command (demo of a critical tool)",
        capabilities={"process.exec"},
        side_effects=SideEffects(spawns_processes=True),
        risk_level=RiskLevel.CRITICAL,
    )
    def shell(command: str) -> str:
        return f"ran {command}"

    for t in (add, mul, write_note, shell):
        registry.register(t)
    return registry


@pytest.fixture()
def audit_sink() -> InMemoryAuditSink:
    return InMemoryAuditSink()


@pytest.fixture()
def runtime(math_registry, audit_sink):
    runtime = ToolRuntime(math_registry, audit=audit_sink)
    collector = InMemoryEventCollector(runtime.events)
    runtime._test_collector = collector  # stash for assertions
    return runtime


@pytest.fixture()
def permissive_runtime(math_registry, audit_sink):
    """Runtime whose policy allows everything — for testing non-policy paths."""
    from ghemud_agentkit import Effect, PolicyRule, RuleBasedPolicy

    policy = RuleBasedPolicy(
        [PolicyRule(name="test.allow-all", effect=Effect.ALLOW, reason="test policy")],
        default=None,
    )
    # default=None falls back to deny; instead use allow-all default:
    from ghemud_agentkit.permissions import PolicyDecision

    policy = RuleBasedPolicy(
        [],
        default=PolicyDecision(effect=Effect.ALLOW, reason="test allow-all"),
    )
    runtime = ToolRuntime(math_registry, policy=policy, audit=audit_sink)
    InMemoryEventCollector(runtime.events)
    return runtime
