"""Optional interoperability adapters (MCP, provider SDKs).

Importing this package never imports optional dependencies; each adapter
raises :class:`ghemud_agentkit.errors.InteroperabilityError` with install
instructions when its dependency is missing (engineering requirement 16).
"""

from ghemud_agentkit.interop.mcp import MCPBridge, MCPToolServer

__all__ = ["MCPBridge", "MCPToolServer"]
