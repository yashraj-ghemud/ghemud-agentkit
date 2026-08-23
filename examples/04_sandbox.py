"""Sandbox boundary: hard timeout kills for external commands.

Run:  python examples/04_sandbox.py

This example demonstrates the *reliability* sandbox (process + SIGKILL on
timeout). It is NOT a security sandbox — see docs/security.md.
"""

import asyncio

from ghemud_agentkit import (
    InMemoryAuditSink,
    SideEffects,
    ToolRegistry,
    ToolRuntime,
)
from ghemud_agentkit.middleware import InvocationGate, MiddlewareChain
from ghemud_agentkit.sandbox import SandboxRequest, SubprocessSandboxExecutor
from ghemud_agentkit.tools.base import RiskLevel
from ghemud_agentkit.tools.decorator import tool

executor = SubprocessSandboxExecutor()


@tool(
    description="Run a short shell command in the subprocess sandbox.",
    capabilities={"process.exec"},
    side_effects=SideEffects(spawns_processes=True),
    risk_level=RiskLevel.CRITICAL,
    timeout=10.0,
)
async def shell(command: list[str], timeout: float = 5.0) -> dict:
    """Run a command with a hard timeout kill."""
    result = await executor.execute(SandboxRequest(command=command, timeout=min(timeout, 5.0)))
    return result.as_dict()


class CommandAllowlistMiddleware:
    """Demo middleware: only allowlisted commands may run."""

    ALLOWED_PREFIXES = ("echo", "python3 -c 'print", "true")

    @property
    def name(self) -> str:
        return "command-allowlist"

    def before_invoke(self, gate: InvocationGate):
        command = gate.arguments.get("command") or []
        if (
            command
            and isinstance(command[0], str)
            and any(command[0] == prefix.split()[0] for prefix in self.ALLOWED_PREFIXES)
        ):
            return None
        from ghemud_agentkit.errors import PolicyDeniedError

        raise PolicyDeniedError(
            f"command {command[:1]!r} is not on the allowlist", capabilities=["process.exec"]
        )

    def after_invoke(self, gate: InvocationGate, result):
        return None


async def main() -> None:
    registry = ToolRegistry()
    registry.register(shell)

    # For this demo we explicitly allow the (critical) sandboxed shell tool,
    # but middleware still gates every command through an allowlist.
    from ghemud_agentkit import Effect

    policy = type(
        "DemoPolicy",
        (),
        {
            "evaluate": lambda self, request: __import__(
                "ghemud_agentkit.permissions", fromlist=["PolicyDecision"]
            ).PolicyDecision(effect=Effect.ALLOW, reason="demo policy", matched_rule="demo"),
        },
    )()

    middleware = MiddlewareChain()
    middleware.add(CommandAllowlistMiddleware())

    runtime = ToolRuntime(registry, policy=policy, audit=InMemoryAuditSink(), middleware=middleware)

    result = await runtime.run("shell", {"command": ["echo", "hello sandbox"]})
    print("echo ->", result.content["stdout"].strip())

    # Not on the allowlist -> denied by middleware before execution.
    denied = await runtime.run("shell", {"command": ["curl", "http://example.com"]})
    print("curl ->", denied.error.kind.value, "|", denied.error.message)

    # Hard timeout: the process group is SIGKILLed.
    timed_out = await runtime.run(
        "shell", {"command": ["python3", "-c", "import time; time.sleep(60)"], "timeout": 0.3}
    )
    print("sleep -> timed_out =", timed_out.content["timed_out"])


if __name__ == "__main__":
    asyncio.run(main())
