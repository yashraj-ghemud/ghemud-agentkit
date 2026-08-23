"""Invocation tracing: record structured traces, replay them deterministically.

A *trace* is the complete observable story of invocations: every event, the
audit record chain, and the tool results, serialized as JSONL. Traces make
"reproduce this incident" a one-liner:

* :class:`TraceRecorder` subscribes to an event bus and audit sink and
  appends a structured log (newline-delimited JSON, one record per line).
* :func:`replay_trace` re-runs recorded invocations through a runtime — same
  tools, same arguments, fresh policy evaluation. **Replay is not a
  time machine**: side effects happen again (that is the point — you replay
  against a fixed environment), and policies are re-evaluated with current
  rules, so a tool the policy now denies is denied in the replay.

Trace files are safe to share: arguments in events and audit records are
already redacted by the emission-time redaction pipeline.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping
from typing import Any, TextIO

from ghemud_agentkit.audit import AuditRecord, AuditSink, InMemoryAuditSink
from ghemud_agentkit.events import Event, EventBus
from ghemud_agentkit.results import ToolResult

__all__ = ["TraceRecorder", "load_trace", "replay_trace", "trace_summary"]

TRACE_FORMAT_VERSION = 1


class TraceRecorder:
    """Records events + audit records + results to a JSONL file or stream.

    The recorder is a passive observer: it subscribes to the bus and sink at
    construction and never misses records emitted afterwards. Write failures
    propagate — a trace that silently stops recording is a lie with a
    timestamp.
    """

    def __init__(
        self,
        path_or_stream: str | TextIO | None = None,
        *,
        bus: EventBus,
        audit: AuditSink | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._owns_file = False
        if isinstance(path_or_stream, str):
            self._file: TextIO = open(path_or_stream, "a", encoding="utf-8")  # noqa: SIM115
            self._owns_file = True
        elif path_or_stream is not None:
            self._file = path_or_stream
        else:
            import io

            self._file = io.StringIO()
            self._owns_file = True
        self._header_written = False
        bus.subscribe(self._on_event)
        if isinstance(audit, InMemoryAuditSink):
            audit.subscribe_sink(self._on_audit_record)
        self._record_count = 0

    def _write(self, record: dict[str, Any]) -> None:
        with self._lock:
            if not self._header_written:
                self._file.write(
                    json.dumps(
                        {
                            "kind": "trace_header",
                            "version": TRACE_FORMAT_VERSION,
                            "created_at": time.time(),
                        }
                    )
                    + "\n"
                )
                self._header_written = True
            self._file.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            self._file.flush()
            self._record_count += 1

    def _on_event(self, event: Event) -> None:
        self._write({"kind": "event", **event.as_dict()})

    def _on_audit_record(self, record: AuditRecord) -> None:
        self._write({"kind": "audit", **record.as_dict()})

    def record_result(self, result: ToolResult) -> None:
        """Record a tool result (call from application code after run())."""
        self._write(
            {
                "kind": "result",
                "invocation_id": result.invocation_id,
                "tool": result.tool_name,
                "status": result.status.value,
                "attempts": result.attempts,
                "duration": result.duration,
                "error": result.error.as_dict() if result.error else None,
            }
        )

    @property
    def record_count(self) -> int:
        return self._record_count

    def close(self) -> None:
        if self._owns_file and not self._file.closed:
            self._file.close()

    def read_back(self) -> str:
        """Contents when recording into memory (no path/stream given)."""
        getter = getattr(self._file, "getvalue", None)
        if callable(getter):
            return str(getter())
        return self._file.read()


def load_trace(path: str) -> list[dict[str, Any]]:
    """Load trace records from a JSONL file, validating the header."""
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("kind") == "trace_header":
                version = record.get("version")
                if version != TRACE_FORMAT_VERSION:
                    raise ValueError(
                        f"trace format version {version!r} not supported "
                        f"(expected {TRACE_FORMAT_VERSION})"
                    )
                continue
            records.append(record)
    return records


def trace_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate a loaded trace into an operator-readable summary."""
    events = [r for r in records if r.get("kind") == "event"]
    audits = [r for r in records if r.get("kind") == "audit"]
    results = [r for r in records if r.get("kind") == "result"]
    by_type: dict[str, int] = {}
    for event in events:
        by_type[event["type"]] = by_type.get(event["type"], 0) + 1
    invocations = {r["invocation_id"] for r in audits if r.get("invocation_id")}
    return {
        "events": len(events),
        "event_types": dict(sorted(by_type.items())),
        "audit_records": len(audits),
        "invocations": len(invocations),
        "results": {
            "total": len(results),
            "succeeded": sum(1 for r in results if r.get("status") == "success"),
            "failed": sum(1 for r in results if r.get("status") == "error"),
        },
        "tools_invoked": sorted({r["tool"] for r in audits if r.get("tool")}),
    }


async def replay_trace(
    path: str,
    runtime: Any,
    *,
    stop_on_error: bool = True,
) -> list[ToolResult]:
    """Re-run every invocation recorded in a trace file through ``runtime``.

    Arguments are re-validated and policies are re-evaluated with the
    *current* policy — replay is a controlled reproduction, not blind
    playback. If the recorded arguments came from an audit record, only the
    redacted form is available; such replays exercise the pipeline (policy,
    validation shape, tool behavior) rather than reproducing exact secrets,
    which is the correct posture for a security tool.
    """
    records = load_trace(path)
    results: list[ToolResult] = []
    for record in records:
        if record.get("kind") != "replay_input":
            continue
        result = await runtime.run(record["tool"], record.get("arguments") or {})
        results.append(result)
        if stop_on_error and not result.ok:
            break
    return results


def append_replay_input(path: str, tool: str, arguments: Mapping[str, Any]) -> None:
    """Append an explicit replayable input record to a trace file.

    Event/audit records alone carry redacted arguments; when an operator
    wants a *replayable* trace they record explicit inputs for tools where
    the arguments are not secret. This is an explicit, opt-in act — Ghemud AgentKit
    never writes unredacted arguments silently.
    """
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"kind": "replay_input", "tool": tool, "arguments": dict(arguments)}) + "\n"
        )
