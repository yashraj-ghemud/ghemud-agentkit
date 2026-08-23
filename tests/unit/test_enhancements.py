"""Tests for iteration-5 enhancements: middleware, sandbox, streaming, digests."""

from __future__ import annotations

import asyncio

import pytest

from ghemud_agentkit import (
    InMemoryAuditSink,
    ToolRegistry,
    ToolRuntime,
    tool,
)
from ghemud_agentkit.errors import PolicyDeniedError, SandboxError
from ghemud_agentkit.middleware import InvocationGate, MiddlewareChain
from ghemud_agentkit.results import ToolResult
from ghemud_agentkit.sandbox import (
    SANDBOX_TRUST_BOUNDARY,
    SandboxRequest,
    SubprocessSandboxExecutor,
)
from ghemud_agentkit.tracing import TraceRecorder, load_trace, trace_summary

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


class RecordingMiddleware:
    def __init__(self) -> None:
        self.before_calls: list[str] = []
        self.after_calls: list[str] = []

    @property
    def name(self) -> str:
        return "recording"

    def before_invoke(self, gate: InvocationGate):
        self.before_calls.append(gate.tool_name)
        return None

    def after_invoke(self, gate: InvocationGate, result: ToolResult):
        self.after_calls.append(gate.tool_name)
        return None


class ArgAdjustingMiddleware:
    @property
    def name(self) -> str:
        return "adjust"

    def before_invoke(self, gate: InvocationGate):
        adjusted = dict(gate.arguments)
        if "b" in adjusted and isinstance(adjusted.get("b"), int):
            adjusted["b"] = adjusted["b"] + 1  # within-schema adjustment
        return adjusted

    def after_invoke(self, gate: InvocationGate, result: ToolResult):
        return None


class VetoingMiddleware:
    @property
    def name(self) -> str:
        return "veto"

    def before_invoke(self, gate: InvocationGate):
        if gate.tool_name == "sensitive":
            raise PolicyDeniedError("vetoed by middleware")
        return None

    def after_invoke(self, gate: InvocationGate, result: ToolResult):
        return None


class ResultScrubbingMiddleware:
    @property
    def name(self) -> str:
        return "scrub"

    def before_invoke(self, gate: InvocationGate):
        return None

    def after_invoke(self, gate: InvocationGate, result: ToolResult):
        if result.ok and isinstance(result.content, dict) and "internal" in result.content:
            content = dict(result.content)
            content["internal"] = "[scrubbed]"
            return ToolResult(
                status=result.status,
                content=content,
                human_text=result.human_text,
                metadata=result.metadata,
                error=result.error,
                invocation_id=result.invocation_id,
                tool_name=result.tool_name,
                duration=result.duration,
                attempts=result.attempts,
            )
        return None


def _registry() -> ToolRegistry:
    registry = ToolRegistry()

    @tool(description="Add")
    def add(a: int, b: int = 0) -> int:
        """Add."""
        return a + b

    @tool(description="Sensitive")
    def sensitive(x: int) -> int:
        """Secret calc."""
        return x

    @tool(description="Structured")
    def structured() -> dict:
        """Return dict."""
        return {"internal": "db-password-123", "public": "hello"}

    for t in (add, sensitive, structured):
        registry.register(t)
    return registry


async def test_middleware_observes_invocations() -> None:
    recording = RecordingMiddleware()
    chain = MiddlewareChain()
    chain.add(recording)
    runtime = ToolRuntime(_registry(), audit=InMemoryAuditSink(), middleware=chain)

    result = await runtime.run("add", {"a": 1, "b": 2})
    assert result.ok
    assert recording.before_calls == ["add"]
    assert recording.after_calls == ["add"]


async def test_middleware_can_adjust_arguments_within_schema() -> None:
    chain = MiddlewareChain()
    chain.add(ArgAdjustingMiddleware())
    runtime = ToolRuntime(_registry(), audit=InMemoryAuditSink(), middleware=chain)

    result = await runtime.run("add", {"a": 10, "b": 5})
    assert result.content == 16  # b adjusted 5 -> 6


async def test_middleware_veto_becomes_policy_denial() -> None:
    chain = MiddlewareChain()
    chain.add(VetoingMiddleware())
    runtime = ToolRuntime(_registry(), audit=InMemoryAuditSink(), middleware=chain)

    result = await runtime.run("sensitive", {"x": 1})
    from ghemud_agentkit.results import FailureKind

    assert not result.ok
    assert result.error.kind is FailureKind.POLICY
    assert "vetoed by middleware" in result.error.message


async def test_middleware_result_scrubbing() -> None:
    chain = MiddlewareChain()
    chain.add(ResultScrubbingMiddleware())
    runtime = ToolRuntime(_registry(), audit=InMemoryAuditSink(), middleware=chain)

    result = await runtime.run("structured", {})
    assert result.content["internal"] == "[scrubbed]"
    assert result.content["public"] == "hello"


async def test_middleware_onion_ordering() -> None:
    order: list[str] = []

    class First:
        name = "first"

        def before_invoke(self, gate):
            order.append("before:first")
            return None

        def after_invoke(self, gate, result):
            order.append("after:first")
            return None

    class Second:
        name = "second"

        def before_invoke(self, gate):
            order.append("before:second")
            return None

        def after_invoke(self, gate, result):
            order.append("after:second")
            return None

    chain = MiddlewareChain()
    chain.add(First())
    chain.add(Second())
    runtime = ToolRuntime(_registry(), audit=InMemoryAuditSink(), middleware=chain)
    await runtime.run("add", {"a": 1})
    assert order == ["before:first", "before:second", "after:second", "after:first"]


def test_middleware_chain_rejects_non_middleware() -> None:
    chain = MiddlewareChain()
    with pytest.raises(TypeError):
        chain.add(object())


# ---------------------------------------------------------------------------
# Sandbox executor
# ---------------------------------------------------------------------------


async def test_subprocess_sandbox_executes_and_captures() -> None:
    executor = SubprocessSandboxExecutor()
    result = await executor.execute(
        SandboxRequest(
            command=["python3", "-c", "print('hello from sandbox')"],
            timeout=10.0,
        )
    )
    assert result.ok
    assert "hello from sandbox" in result.stdout


async def test_subprocess_sandbox_hard_timeout_kill() -> None:
    executor = SubprocessSandboxExecutor()
    result = await executor.execute(
        SandboxRequest(
            command=["python3", "-c", "import time; time.sleep(60)"],
            timeout=0.3,
        )
    )
    assert result.timed_out
    assert result.killed
    assert result.duration < 5.0  # killed fast, not after 60s
    assert not result.ok


async def test_subprocess_sandbox_kills_process_tree() -> None:
    """Grandchildren die with the child (process-group kill)."""
    executor = SubprocessSandboxExecutor()
    result = await executor.execute(
        SandboxRequest(
            command=[
                "python3",
                "-c",
                "import subprocess, time\n"
                "subprocess.Popen(['python3', '-c', 'import time; time.sleep(60)'])\n"
                "time.sleep(60)\n",
            ],
            timeout=0.5,
        )
    )
    assert result.timed_out
    await asyncio.sleep(0.2)
    # verify no orphaned grandchildren sleepers remain
    probe = await executor.execute(
        SandboxRequest(
            command=["bash", "-c", "pgrep -f 'time.sleep(60)' | wc -l"],
            timeout=10.0,
        )
    )
    count = int(probe.stdout.strip() or "0")
    assert count == 0, f"expected no orphan processes, found {count}"


async def test_subprocess_sandbox_rejects_bad_commands() -> None:
    executor = SubprocessSandboxExecutor()
    with pytest.raises(SandboxError):
        await executor.execute(SandboxRequest(command=[], timeout=1.0))
    with pytest.raises(SandboxError):
        await executor.execute(SandboxRequest(command=[123], timeout=1.0))  # type: ignore[list-item]


async def test_subprocess_sandbox_exit_code_surfaced() -> None:
    executor = SubprocessSandboxExecutor()
    result = await executor.execute(
        SandboxRequest(command=["python3", "-c", "import sys; sys.exit(3)"], timeout=10.0)
    )
    assert not result.ok
    assert result.exit_code == 3


async def test_sandboxed_exec_tool_goes_through_pipeline() -> None:
    from ghemud_agentkit.results import FailureKind
    from ghemud_agentkit.sandbox import make_sandboxed_exec_tool

    registry = _registry()
    registry.register(make_sandboxed_exec_tool(SubprocessSandboxExecutor()))
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())

    # CRITICAL risk: default policy denies — sandbox does not bypass policy
    denied = await runtime.run(
        "process.exec_sandboxed",
        {"command": ["python3", "-c", "print('x')"]},
    )
    assert denied.error.kind is FailureKind.POLICY


def test_trust_boundary_documented() -> None:
    assert "NOT" in SANDBOX_TRUST_BOUNDARY


# ---------------------------------------------------------------------------
# Streaming tools
# ---------------------------------------------------------------------------


async def test_streaming_tool_aggregates_in_normal_run() -> None:
    registry = ToolRegistry()

    @tool(description="Stream numbers")
    async def counter(n: int):
        for i in range(n):
            yield i

    registry.register(counter)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())

    result = await runtime.run("counter", {"n": 4})
    assert result.ok
    assert result.content == [0, 1, 2, 3]


async def test_run_stream_yields_chunks_then_result() -> None:
    registry = ToolRegistry()

    @tool(description="Stream numbers")
    async def counter(n: int):  # type: ignore[no-untyped-def]
        for i in range(n):
            await asyncio.sleep(0.001)
            yield i

    registry.register(counter)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())

    chunks = []
    final = None
    async for item in runtime.run_stream("counter", {"n": 3}):
        if isinstance(item, ToolResult):
            final = item
        else:
            chunks.append(item)

    assert chunks == [0, 1, 2]
    assert final is not None and final.ok
    assert final.content == [0, 1, 2]


async def test_run_stream_with_non_streaming_tool() -> None:
    registry = ToolRegistry()

    @tool(description="Add")
    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    registry.register(add)
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())

    items = [item async for item in runtime.run_stream("add", {"a": 1, "b": 2})]
    assert len(items) == 1
    assert isinstance(items[0], ToolResult)
    assert items[0].content == 3


async def test_streaming_tool_audited_normally() -> None:
    registry = ToolRegistry()
    audit = InMemoryAuditSink()

    @tool(description="Stream")
    async def streamer():
        yield "a"
        yield "b"

    registry.register(streamer)
    runtime = ToolRuntime(registry, audit=audit)
    result = await runtime.run("streamer", {})
    assert result.ok
    assert audit.records[0].result_status == "succeeded"


# ---------------------------------------------------------------------------
# Schema digests (consistency proof)
# ---------------------------------------------------------------------------


def test_tool_spec_digest_stable_and_content_addressed() -> None:
    registry = _registry()
    add = registry.get("add")
    digest_one = add.spec.digest()
    digest_two = add.spec.digest()
    assert digest_one == digest_two  # stable within a process
    assert len(digest_one) == 64  # sha256 hex

    other = registry.get("sensitive")
    assert other.spec.digest() != digest_one  # content-addressed


def test_mcp_bridge_digest_matches_local() -> None:
    from ghemud_agentkit.interop.mcp import MCPBridge

    registry = _registry()
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())
    bridge = MCPBridge(registry, runtime)
    definitions = bridge.tool_definitions()
    local_doc = registry.discovery_documents()[0]
    assert definitions[0]["inputSchema"] == local_doc["parameters"]


# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------


async def test_trace_recorder_and_summary(tmp_path) -> None:
    from ghemud_agentkit.events import EventBus

    trace_path = tmp_path / "trace.jsonl"
    bus = EventBus()
    audit = InMemoryAuditSink()
    recorder = TraceRecorder(str(trace_path), bus=bus, audit=audit)

    bus.emit(
        __import__("ghemud_agentkit.events", fromlist=["EventType"]).EventType.INVOCATION_REQUESTED,
        invocation_id="inv-1",
        data={"tool": "add"},
    )
    audit.record(
        invocation_id="inv-1",
        tool="add",
        policy_decision="allow",
        arguments={"a": 1},
        result_status="succeeded",
    )
    recorder.close()

    records = load_trace(str(trace_path))
    summary = trace_summary(records)
    assert summary["events"] == 1
    assert summary["audit_records"] == 1
    assert summary["tools_invoked"] == ["add"]


async def test_trace_contains_no_secrets(tmp_path) -> None:
    from ghemud_agentkit.events import EventBus

    trace_path = tmp_path / "trace.jsonl"
    bus = EventBus()
    audit = InMemoryAuditSink()
    recorder = TraceRecorder(str(trace_path), bus=bus, audit=audit)

    bus.emit(
        __import__("ghemud_agentkit.events", fromlist=["EventType"]).EventType.INVOCATION_REQUESTED,
        invocation_id="inv-1",
        data={"api_key": "sk-12345678901234567890"},
    )
    recorder.close()

    with open(trace_path) as handle:
        content = handle.read()
    assert "sk-12345678901234567890" not in content
