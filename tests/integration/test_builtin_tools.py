"""Integration tests for the built-in tools against real local resources.

The http.get tests run a loopback-only HTTP server on an ephemeral port —
network access to the outside world is never required (the test suite must
stay hermetic), but the *real* urllib code path is exercised, including the
SSRF guards.
"""

from __future__ import annotations

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ghemud_agentkit import InMemoryAuditSink, ToolRegistry, ToolRuntime
from ghemud_agentkit.approvals import ApprovalManager, StaticProvider
from ghemud_agentkit.results import FailureKind
from ghemud_agentkit.tools.builtin import make_http_get, make_read_text_file, make_write_text_file


def _approved_runtime(registry: ToolRegistry) -> ToolRuntime:
    """Runtime whose approval gate approves (medium-risk tools need it)."""
    return ToolRuntime(
        registry,
        audit=InMemoryAuditSink(),
        approvals=ApprovalManager(StaticProvider(approved=True, decided_by="test")),
    )


@pytest.fixture()
def loopback_server():
    """Tiny HTTP server bound to 127.0.0.1 with two routes."""
    requests_seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests_seen.append(self.path)
            if self.path == "/hello":
                body = b"hello from loopback"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/large":
                body = b"x" * (2 * 1024 * 1024)  # exceeds the tool's 1 MiB cap
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        def log_message(self, *args: object) -> None:
            pass  # keep test output quiet

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", requests_seen
    finally:
        server.shutdown()
        server.server_close()


async def test_http_get_success(loopback_server) -> None:
    base_url, seen = loopback_server
    registry = ToolRegistry()
    registry.register(make_http_get(timeout=5.0))
    runtime = _approved_runtime(registry)

    result = await runtime.run("http.get", {"url": f"{base_url}/hello"})
    assert result.ok, result.error
    assert "hello from loopback" in result.content
    assert seen == ["/hello"]


async def test_http_get_http_error_status_surfaced(loopback_server) -> None:
    base_url, _ = loopback_server
    registry = ToolRegistry()
    registry.register(make_http_get(timeout=5.0))
    runtime = _approved_runtime(registry)

    result = await runtime.run("http.get", {"url": f"{base_url}/missing"})
    assert result.ok  # HTTP errors are data, not tool failures
    assert result.content.startswith("HTTP 404")


async def test_http_get_response_size_capped(loopback_server) -> None:
    base_url, _ = loopback_server
    registry = ToolRegistry()
    registry.register(make_http_get(timeout=5.0, max_bytes=64 * 1024))
    runtime = _approved_runtime(registry)

    result = await runtime.run("http.get", {"url": f"{base_url}/large"})
    assert result.ok
    assert len(result.content) < 200_000  # truncated, not 2 MiB


async def test_http_get_rejects_non_http_schemes() -> None:
    registry = ToolRegistry()
    registry.register(make_http_get())
    runtime = _approved_runtime(registry)

    for scheme in ("file:///etc/passwd", "ftp://example.com/x", "gopher://x"):
        result = await runtime.run("http.get", {"url": scheme})
        assert not result.ok
        assert result.error.kind is FailureKind.APPLICATION
        assert "not allowed" in result.error.message


async def test_http_get_host_allowlist_enforced(loopback_server) -> None:
    base_url, _ = loopback_server
    registry = ToolRegistry()
    registry.register(make_http_get(allowed_hosts=["api.example.com"], timeout=5.0))
    runtime = _approved_runtime(registry)

    result = await runtime.run("http.get", {"url": f"{base_url}/hello"})
    assert not result.ok
    assert "not in the allowed list" in result.error.message


async def test_http_get_rate_limited_by_declaration() -> None:
    # The builtin declares 30 rpm / burst 5; hammering it trips the limiter.
    registry = ToolRegistry()
    registry.register(make_http_get(timeout=5.0))
    runtime = _approved_runtime(registry)

    outcomes = await asyncio.gather(
        *(runtime.run("http.get", {"url": "http://127.0.0.1:1/"}) for _ in range(8))
    )
    kinds = {r.error.kind if r.error else None for r in outcomes}
    # The burst cap is 5 tokens: at least one of eight concurrent calls must
    # be rejected as RATE_LIMIT before dispatch.
    assert FailureKind.RATE_LIMIT in kinds


async def test_fs_roundtrip_write_then_read(tmp_path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    registry = ToolRegistry()
    registry.register(make_write_text_file([workspace]))
    registry.register(make_read_text_file([workspace]))

    # Writes are MEDIUM risk: approve them through a static provider.
    from ghemud_agentkit.approvals import ApprovalManager, StaticProvider

    approvals = ApprovalManager(StaticProvider(approved=True, decided_by="test"))
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink(), approvals=approvals)

    written = await runtime.run(
        "fs.write_text", {"path": "note.txt", "content": "ghemud_agentkit was here"}
    )
    assert written.ok, written.error

    read = await runtime.run("fs.read_text", {"path": "note.txt"})
    assert read.ok
    assert read.content == "ghemud_agentkit was here"

    appended = await runtime.run(
        "fs.write_text", {"path": "note.txt", "content": " twice", "append": True}
    )
    assert appended.ok
    read_again = await runtime.run("fs.read_text", {"path": "note.txt"})
    assert read_again.content == "ghemud_agentkit was here twice"


async def test_fs_read_missing_file_is_application_error(tmp_path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    registry = ToolRegistry()
    registry.register(make_read_text_file([workspace]))
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())

    result = await runtime.run("fs.read_text", {"path": "ghost.txt"})
    assert not result.ok
    assert result.error.kind is FailureKind.APPLICATION


async def test_fs_read_refuses_oversized_file(tmp_path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    big = workspace / "big.txt"
    big.write_text("z" * 2048)
    registry = ToolRegistry()
    registry.register(make_read_text_file([workspace], max_bytes=1024))
    runtime = ToolRuntime(registry, audit=InMemoryAuditSink())

    result = await runtime.run("fs.read_text", {"path": "big.txt"})
    assert not result.ok
    assert "larger than" in result.error.message
