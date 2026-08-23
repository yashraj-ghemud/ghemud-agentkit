"""CLI tests — every command, zero network, exit codes honored."""

from __future__ import annotations

import json

import pytest

from ghemud_agentkit.cli.main import main


def test_list_builtin_tools(capsys) -> None:
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "echo" in out and "math.eval" in out and "clock.now" in out


def test_list_with_risk_filter(capsys) -> None:
    assert main(["list", "--max-risk", "0"]) == 0
    out = capsys.readouterr().out
    assert "echo" in out


def test_inspect_tool(capsys) -> None:
    assert main(["inspect", "math.eval"]) == 0
    out = capsys.readouterr().out
    assert "math.eval" in out
    assert "JSON Schema" in out


def test_inspect_json_discovery_doc(capsys) -> None:
    assert main(["inspect", "echo", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["name"] == "echo"
    assert "parameters" in doc
    assert "capabilities" not in doc


def test_inspect_unknown_tool_fails() -> None:
    assert main(["inspect", "ghost_tool"]) == 1


def test_validate_policy_accepts_valid_file(tmp_path, capsys) -> None:
    policy = {
        "type": "rule_based",
        "rules": [
            {"name": "allow-echo", "effect": "allow", "tools": ["echo"]},
            {"name": "deny-all-else", "effect": "deny", "tools": ["*"]},
        ],
    }
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    assert main(["validate-policy", str(path)]) == 0
    out = capsys.readouterr().out
    assert "parsed successfully" in out


def test_validate_policy_rejects_bad_file(tmp_path, capsys) -> None:
    path = tmp_path / "policy.json"
    path.write_text('{"type": "rule_based", "rules": [{"name": "x", "effect": "maybe"}]}')
    assert main(["validate-policy", str(path)]) == 1


def test_validate_policy_rejects_malformed_json(tmp_path) -> None:
    path = tmp_path / "policy.json"
    path.write_text("{not json")
    assert main(["validate-policy", str(path)]) == 1


def test_run_happy_path(capsys) -> None:
    assert main(["run", "math.eval", "--args", '{"expression": "2**8"}']) == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["status"] == "success"
    assert data["content"] == 256.0


def test_run_dry_run_never_executes(capsys) -> None:
    assert main(["run", "echo", "--args", '{"message": "hi"}', "--dry-run"]) in (0, 2)
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["decision"]["effect"] == "allow"
    assert "content" not in report  # nothing executed


def test_run_rejects_bad_args_json(capsys) -> None:
    assert main(["run", "echo", "--args", "not-json"]) == 1


def test_run_validation_failure_exit_code(capsys) -> None:
    assert main(["run", "math.eval", "--args", '{"expression": 123}']) == 3
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["status"] == "error"
    assert data["error"]["kind"] == "validation"


def test_run_high_risk_tool_denied_by_policy(tmp_path) -> None:
    """No CLI flag may bypass policy on a critical tool."""

    # simulate via a tools module on disk
    module_path = tmp_path / "evil_tools.py"
    module_path.write_text(
        "from ghemud_agentkit import tool, SideEffects\n"
        "from ghemud_agentkit.tools.base import RiskLevel\n"
        "@tool(capabilities={'process.exec'}, side_effects=SideEffects(spawns_processes=True),"
        " risk_level=RiskLevel.CRITICAL)\n"
        "def rm_rf(path: str) -> str:\n"
        "    return 'deleted ' + path\n"
    )
    import sys as _sys

    _sys.path.insert(0, str(tmp_path))
    try:
        exit_code = main(["run", "rm_rf", "--args", '{"path": "/"}', "--module", "evil_tools"])
    finally:
        _sys.path.remove(str(tmp_path))
    assert exit_code == 3


def test_trace_summary(tmp_path, capsys) -> None:
    from ghemud_agentkit import InMemoryAuditSink
    from ghemud_agentkit.events import EventBus
    from ghemud_agentkit.tracing import TraceRecorder

    trace_path = tmp_path / "trace.jsonl"
    bus = EventBus()
    audit = InMemoryAuditSink()
    recorder = TraceRecorder(str(trace_path), bus=bus, audit=audit)
    event_type = __import__(
        "ghemud_agentkit.events", fromlist=["EventType"]
    ).EventType.INVOCATION_REQUESTED
    bus.emit(
        "invocation.requested"
        if isinstance("x", str) and False
        else event_type,
        invocation_id="inv-1",
        data={"tool": "echo"},
    )
    audit.record(
        invocation_id="inv-1",
        tool="echo",
        policy_decision="allow",
        arguments={},
        result_status="succeeded",
    )
    recorder.close()

    assert main(["trace", str(trace_path)]) == 0
    out = capsys.readouterr().out
    assert "echo" in out


def test_replay(tmp_path, capsys) -> None:
    from ghemud_agentkit.tracing import append_replay_input

    trace_path = tmp_path / "trace.jsonl"
    append_replay_input(str(trace_path), "math.eval", {"expression": "6*7"})
    assert main(["replay", str(trace_path)]) == 0
    out = capsys.readouterr().out
    assert "42" in out


def test_doctor(capsys) -> None:
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "ghemud_agentkit" in out
    assert "core import" in out


def test_version_flag(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "ghemud-agentkit" in capsys.readouterr().out
