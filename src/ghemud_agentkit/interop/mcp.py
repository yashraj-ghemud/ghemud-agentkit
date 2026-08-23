"""MCP (Model Context Protocol) interoperability — an optional adapter.

**Direction:** expose local Ghemud AgentKit tools through an MCP-compatible server
so any MCP client (Claude Desktop, IDE agents, other runtimes) can discover
and call them.

Design guarantees:

* **Optional dependency** — importing this module never requires ``mcp``;
  constructing :class:`MCPToolServer` without it raises
  :class:`InteroperabilityError` naming the extra to install
  (engineering requirement 16).
* **No transport assumptions in core** — this module is the *only* place
  MCP wire types appear. The core runtime, registry, and schema modules are
  untouched; MCP server types never leak into the public core API.
* **Schema consistency** — MCP tool definitions are generated from the same
  :meth:`ToolSpec.discovery_document` used for local discovery and
  validated by the same pipeline. What the MCP client sees is byte-for-byte
  what the runtime enforces (engineering requirement 15/16).
* **Full pipeline on MCP calls** — remote calls go through
  :class:`ToolRuntime.run`, so validation, policy, approvals, budgets,
  rate limits, and audit apply identically to local calls. An MCP client
  gets no privilege bypass by virtue of being remote.

The bridge logic (:class:`MCPBridge`) is deliberately transport-free and
unit-testable without ``mcp`` installed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ghemud_agentkit.errors import InteroperabilityError
from ghemud_agentkit.registry import ToolRegistry
from ghemud_agentkit.runtime import InvocationMetadata, ToolRuntime

__all__ = ["MCPBridge", "MCPToolServer", "require_mcp"]


def require_mcp() -> Any:
    """Import and return the ``mcp`` package or raise a helpful error."""
    try:
        import mcp

        return mcp
    except ImportError as exc:
        raise InteroperabilityError(
            "the mcp package is required for MCP interoperability; "
            'install it with: pip install "ghemud_agentkit[mcp]"',
            missing_dependency="mcp",
        ) from exc


class MCPBridge:
    """Transport-free bridge: MCP request shapes ⇄ Ghemud AgentKit runtime.

    Having this layer separate from the actual MCP server means the mapping
    logic — discovery documents, argument encoding, error normalization — is
    testable without the optional dependency installed.
    """

    def __init__(self, registry: ToolRegistry, runtime: ToolRuntime) -> None:
        self._registry = registry
        self._runtime = runtime

    def tool_definitions(self, *, max_risk_level: int | None = None) -> list[dict[str, Any]]:
        """MCP tool definitions, one per discoverable tool.

        Shape: ``{"name", "description", "inputSchema"}`` — the MCP standard
        fields, sourced from the same discovery documents used locally.
        """
        definitions = []
        for doc in self._registry.discovery_documents(max_risk_level=max_risk_level):
            definitions.append(
                {
                    "name": doc["name"],
                    "description": doc["description"],
                    "inputSchema": doc["parameters"],
                }
            )
        return definitions

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None,
        *,
        actor_id: str | None = "mcp-client",
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute an MCP-originated tool call through the full pipeline."""
        result = await self._runtime.run(
            name,
            dict(arguments or {}),
            metadata=InvocationMetadata(actor_id=actor_id, agent_id=agent_id),
        )
        # MCP results are content blocks; we return a structured payload the
        # server layer can map to text/JSON content.
        return {
            "ok": result.ok,
            "content": result.content if result.ok else None,
            "error": result.error.as_dict() if result.error else None,
            "invocation_id": result.invocation_id,
        }

    def error_response(self, message: str) -> dict[str, Any]:
        """Normalized MCP error payload (no internal details)."""
        return {"ok": False, "error": {"kind": "error", "message": message[:500]}}


class MCPToolServer:
    """Wrap an Ghemud AgentKit registry + runtime as an MCP server.

    Usage (with ``mcp`` installed)::

        from ghemud_agentkit.interop.mcp import MCPToolServer
        from ghemud_agentkit import ToolRegistry, ToolRuntime

        server = MCPToolServer(registry, runtime)
        # server.run_stdio() or server.sse_app() — delegates to the mcp SDK
    """

    def __init__(
        self,
        registry: ToolRegistry,
        runtime: ToolRuntime,
        *,
        server_name: str = "ghemud_agentkit",
    ) -> None:
        mcp = require_mcp()  # raises InteroperabilityError if missing
        self._bridge = MCPBridge(registry, runtime)
        self._mcp = mcp

        try:
            from mcp.server import Server
            from mcp.server.stdio import stdio_server
        except ImportError as exc:  # pragma: no cover - SDK layout variance
            raise InteroperabilityError(
                f"installed mcp package does not expose the expected server API: {exc}",
                missing_dependency="mcp",
            ) from exc

        self._server: Any = Server(server_name)
        self._stdio_server = stdio_server

        @self._server.list_tools()  # type: ignore[untyped-decorator]
        async def list_tools() -> list[Any]:
            from mcp.types import Tool as MCPTool

            return [
                MCPTool(
                    name=definition["name"],
                    description=definition["description"],
                    inputSchema=definition["inputSchema"],
                )
                for definition in self._bridge.tool_definitions()
            ]

        @self._server.call_tool()  # type: ignore[untyped-decorator]
        async def call_tool(name: str, arguments: dict[str, Any] | None = None) -> list[Any]:
            from mcp.types import TextContent

            outcome = await self._bridge.call_tool(name, arguments)
            return [TextContent(type="text", text=json.dumps(outcome, sort_keys=True))]

    async def run_stdio(self) -> None:
        """Serve over stdio (the standard local-process MCP transport)."""
        async with self._stdio_server() as (read_stream, write_stream):
            await self._server.run(
                read_stream,
                write_stream,
                await self._init_options(),
            )

    async def _init_options(self) -> Any:  # pragma: no cover - SDK-bound
        from mcp.server.models import InitializationOptions

        return InitializationOptions(
            server_name="ghemud_agentkit",
            server_version="0.1.0",
            capabilities=self._server.get_capabilities(
                notification_options=None,
                experimental_capabilities=None,
            ),
        )
