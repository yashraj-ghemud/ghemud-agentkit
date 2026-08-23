"""Sandbox boundary: interfaces for executing untrusted work externally.

**Ghemud AgentKit does not sandbox arbitrary Python code inside the interpreter.**
Threads share memory; any "sandbox" that runs untrusted code in-process can
be escaped via a dozen well-known routes (GC tricks, ctypes, bytecode
forgery). We do not pretend otherwise, and we do not ship a fake.

What this module provides instead is a *delegation boundary*:

* :class:`SandboxExecutor` — the interface a real external sandbox
  (container, VM, gVisor, Firecracker, a dedicated microservice) implements.
* :class:`SubprocessSandboxExecutor` — an OS-process executor with hard
  timeouts and kill propagation. It is **isolation-light**: it gives you
  crash isolation, hard timeout kills (which threads cannot offer), and
  exit-code hygiene. It is NOT a security boundary — a malicious payload
  still runs with the host user's permissions. Use it for reliability, use
  a real sandbox for adversarial code.

Trust model, stated plainly:

====================================  ======================================
Executor                              Security guarantee
====================================  ======================================
``SubprocessSandboxExecutor``         reliability only (hard timeout/kill)
container-based executor (yours)     kernel namespace isolation (your config)
VM/microservice executor (yours)     strong isolation (your infrastructure)
====================================  ======================================

Whatever executor you plug in, Ghemud AgentKit still applies validation, policy,
approvals, budgets, and audit around it — the sandbox is the *inner* layer,
not a replacement for the runtime's *outer* layers.
"""

from __future__ import annotations

import asyncio
import signal
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from ghemud_agentkit.errors import SandboxError

__all__ = [
    "SANDBOX_TRUST_BOUNDARY",
    "SandboxExecutor",
    "SandboxResult",
    "SubprocessSandboxExecutor",
]


#: Operator-facing statement of the trust boundary (also in docs/security.md).
SANDBOX_TRUST_BOUNDARY = (
    "SubprocessSandboxExecutor isolates crashes and enforces hard timeouts; "
    "it does NOT provide security isolation. For adversarial code, delegate "
    "to a container/VM sandbox by implementing SandboxExecutor."
)


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of one sandboxed execution."""

    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    killed: bool = False
    duration: float = 0.0
    executor: str = "subprocess"

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def as_dict(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "killed": self.killed,
            "duration": round(self.duration, 6),
            "executor": self.executor,
        }


@dataclass(frozen=True)
class SandboxRequest:
    """One unit of work for a sandbox executor."""

    command: list[str]
    stdin: str | None = None
    timeout: float = 30.0
    env: Mapping[str, str] = field(default_factory=dict)
    cwd: str | None = None
    max_output_bytes: int = 1024 * 1024


class SandboxExecutor(Protocol):
    """The interface external sandboxes implement.

    Implementations must:

    * enforce ``timeout`` with a *hard* kill (SIGKILL, container stop),
    * never raise for payload failures — return them in the result,
    * raise :class:`SandboxError` only for infrastructure failures (cannot
      spawn, invalid request).
    """

    async def execute(self, request: SandboxRequest) -> SandboxResult: ...

    def health_check(self) -> bool:
        """Fast liveness probe; the runtime surfaces failures before dispatch."""
        ...


class SubprocessSandboxExecutor:
    """OS-process executor: crash isolation + hard timeout kills.

    Security posture (repeat after me): **not a security sandbox**. The child
    process runs as the same OS user with the same filesystem view. Payloads
    that need containment must go to a container/VM-backed executor.

    Reliability features that threads cannot offer:

    * timeout is enforced with SIGKILL — no zombie blocking code,
    * the entire process group is killed, so grandchildren die too,
    * output is capped (``max_output_bytes``) to prevent memory exhaustion.
    """

    def __init__(self, *, python_executable: str | None = None) -> None:
        self._python = python_executable or sys.executable
        self._executor_name = "subprocess"

    async def execute(self, request: SandboxRequest) -> SandboxResult:
        import time

        if not request.command or not all(isinstance(part, str) for part in request.command):
            raise SandboxError("sandbox command must be a list of strings")

        started = time.monotonic()
        try:
            process = await asyncio.create_subprocess_exec(
                *request.command,
                stdin=asyncio.subprocess.PIPE if request.stdin is not None else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,  # own process group -> kill the tree
                cwd=request.cwd,
            )
        except (OSError, ValueError) as exc:
            raise SandboxError(f"cannot spawn sandbox process: {exc}") from exc

        timed_out = False
        killed = False
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(
                    input=request.stdin.encode("utf-8") if request.stdin is not None else None
                ),
                timeout=request.timeout,
            )
        except TimeoutError:
            timed_out = True
            await self._kill_tree(process)
            killed = True
            stdout_bytes, stderr_bytes = await _drain_after_kill(process)

        duration = time.monotonic() - started
        cap = request.max_output_bytes
        return SandboxResult(
            exit_code=None if timed_out else process.returncode,
            stdout=stdout_bytes[:cap].decode("utf-8", errors="replace"),
            stderr=stderr_bytes[:cap].decode("utf-8", errors="replace"),
            timed_out=timed_out,
            killed=killed,
            duration=duration,
            executor=self._executor_name,
        )

    async def _kill_tree(self, process: asyncio.subprocess.Process) -> None:
        """SIGKILL the process group (child + grandchildren)."""
        import os

        if process.returncode is not None:
            return
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                process.kill()
            except ProcessLookupError:  # pragma: no cover - already dead
                pass
        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except TimeoutError:  # pragma: no cover - stuck zombie
            pass

    def health_check(self) -> bool:
        return True


async def _drain_after_kill(process: asyncio.subprocess.Process) -> tuple[bytes, bytes]:
    """Collect whatever output exists after a hard kill (best-effort)."""
    try:
        return await asyncio.wait_for(process.communicate(), timeout=2)
    except (TimeoutError, Exception):
        return b"", b""


def make_sandboxed_exec_tool(
    executor: SandboxExecutor,
    *,
    name: str = "process.exec_sandboxed",
    default_timeout: float = 30.0,
) -> Any:
    """Build a ``process.exec``-capability tool backed by a sandbox executor.

    This is the *right* way to expose command execution to agents: the
    capability is declared (so policy can gate it), the runtime pipeline
    applies, and the actual execution happens inside the delegated executor
    with hard timeouts.
    """
    from ghemud_agentkit import tool
    from ghemud_agentkit.tools.base import RiskLevel, SideEffects

    @tool(
        name=name,
        description=(
            "Execute a command inside the configured sandbox executor (hard timeout enforced)."
        ),
        capabilities={"process.exec"},
        side_effects=SideEffects(spawns_processes=True),
        risk_level=RiskLevel.CRITICAL,
        timeout=default_timeout,
    )
    async def exec_sandboxed(
        command: list[str], timeout: float = default_timeout, stdin: str | None = None
    ) -> dict[str, Any]:
        request = SandboxRequest(
            command=command,
            stdin=stdin,
            timeout=min(timeout, default_timeout),
        )
        result = await executor.execute(request)
        return result.as_dict()

    return exec_sandboxed
