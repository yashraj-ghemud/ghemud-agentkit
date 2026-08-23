"""The ``ghemud_agentkit`` command-line interface.

Subcommands
-----------
- ``list``             — table of registered tools (filter by tags / risk)
- ``inspect NAME``     — full tool declaration + JSON Schema
- ``validate-policy``  — parse and sanity-check a policy file before deploy
- ``run NAME``         — execute a tool through the full runtime pipeline
- ``dry-run NAME``     — validate + authorize only, never execute
- ``trace FILE``       — summarize / inspect a recorded trace
- ``replay FILE``      — re-run recorded invocations (policy re-evaluated)
- ``doctor``           — environment sanity check

Security posture of the CLI: ``run`` **always** constructs a real
:class:`ToolRuntime` — policy checks, validation, rate limits, and audit are
never skipped. There is no ``--yes-i-am-sure`` flag that bypasses policy;
approvals use the interactive console provider when stdin is a TTY and
auto-deny otherwise.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ghemud_agentkit._version import __version__
from ghemud_agentkit.errors import GhemudAgentKitError

if TYPE_CHECKING:
    from ghemud_agentkit import ToolRegistry, ToolRuntime

logger = logging.getLogger("ghemud_agentkit.cli")


# ---------------------------------------------------------------------------
# Tool loading
# ---------------------------------------------------------------------------


def load_registry(module_path: str) -> ToolRegistry:
    """Import a module and collect tools from it.

    A tools module either exposes Tool attributes directly, defines a
    ``register(registry)`` function, or both.
    """
    from ghemud_agentkit import ToolRegistry
    from ghemud_agentkit.tools.base import Tool

    registry = ToolRegistry()
    module = importlib.import_module(module_path)

    register_hook = getattr(module, "register", None)
    if callable(register_hook):
        register_hook(registry)

    for name in dir(module):
        obj = getattr(module, name)
        if isinstance(obj, Tool) and not registry.has(obj.spec.name):
            registry.register(obj)

    if len(registry) == 0:
        raise SystemExit(
            f"module {module_path!r} exposes no tools; define @tool functions, "
            "Tool subclasses, or a register(registry) hook"
        )
    return registry


def _default_registry() -> ToolRegistry:
    """Registry with the built-in demo tools (used when --module is absent)."""
    from ghemud_agentkit import ToolRegistry
    from ghemud_agentkit.tools.builtin import clock_now, echo, safe_math

    registry = ToolRegistry()
    registry.register(echo)
    registry.register(clock_now)
    registry.register(safe_math)
    return registry


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def cmd_list(args: argparse.Namespace) -> int:
    registry = load_registry(args.module) if args.module else _default_registry()
    specs = registry.filter(
        tags=set(args.tags) if args.tags else None,
        max_risk_level=args.max_risk,
    )
    if not specs:
        print("no tools matched the given filters")
        return 1
    print(f"{'TOOL':<24} {'RISK':<8} {'CAPABILITIES':<28} DESCRIPTION")
    print("-" * 100)
    for spec in specs:
        caps = ",".join(sorted(spec.capabilities)) or "-"
        description = spec.description[:52]
        print(f"{spec.name:<24} {spec.risk_level!s:<8} {caps:<28} {description}")
    print(f"\n{len(specs)} tool(s)")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    registry = load_registry(args.module) if args.module else _default_registry()
    try:
        tool = registry.get(args.tool)
    except GhemudAgentKitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(tool.spec.discovery_document(), indent=2, sort_keys=True))
        return 0
    summary = tool.spec.summary()
    print(f"tool:         {summary['name']}")
    print(f"description:  {summary['description']}")
    print(f"risk level:   {summary['risk_level']}")
    print(f"capabilities: {', '.join(summary['capabilities']) or '(none)'}")
    print(f"side effects: {json.dumps(summary['side_effects'])}")
    print(f"idempotent:   {summary['idempotent']}   retryable: {summary['retryable']}")
    print(f"timeout:      {summary['timeout']}s")
    print(f"version:      {summary['version']}")
    print(f"tags:         {', '.join(summary['tags']) or '(none)'}")
    print("\nparameters (JSON Schema):")
    print(json.dumps(dict(tool.spec.args_schema), indent=2, sort_keys=True))
    return 0


def cmd_validate_policy(args: argparse.Namespace) -> int:
    from ghemud_agentkit.permissions import policy_from_dict
    from ghemud_agentkit.tools.base import RiskLevel

    try:
        with open(args.file, encoding="utf-8") as handle:
            definition = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read policy file: {exc}", file=sys.stderr)
        return 1

    try:
        policy = policy_from_dict(definition)
    except (ValueError, TypeError, KeyError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1

    print("policy parsed successfully")
    if hasattr(policy, "rules"):
        print(f"rules ({len(policy.rules)}):")
        for rule in policy.rules:
            tools = ",".join(rule.tools) or "*"
            caps = ",".join(sorted(rule.capabilities)) or "-"
            print(f"  [{rule.effect:<16}] {rule.name:<24} tools={tools} caps={caps}")
    # sanity: evaluate the policy against a synthetic high-risk request
    from ghemud_agentkit.permissions import PermissionRequest

    probe = PermissionRequest(
        tool_name="probe_tool",
        capabilities=frozenset({"process.exec"}),
        arguments={},
        risk_level=RiskLevel.HIGH,
        tags=frozenset(),
    )
    decision = policy.evaluate(probe)
    print(f"\nprobe (high-risk, process.exec): {decision.effect} — {decision.reason}")
    if decision.effect == "allow":
        print(
            "WARNING: this policy allows a high-risk process.exec tool with no "
            "approval step. Confirm this is intentional."
        )
    return 0


def _build_runtime(args: argparse.Namespace, registry: ToolRegistry) -> ToolRuntime:
    from ghemud_agentkit import InMemoryAuditSink, ToolRuntime
    from ghemud_agentkit.approvals import ApprovalManager, InteractiveConsoleProvider
    from ghemud_agentkit.permissions import policy_from_dict

    policy = None
    if args.policy:
        try:
            with open(args.policy, encoding="utf-8") as handle:
                policy = policy_from_dict(json.load(handle))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise SystemExit(f"error: cannot load policy: {exc}") from exc

    provider = InteractiveConsoleProvider() if args.interactive else None
    approvals = ApprovalManager(provider) if provider else None
    return ToolRuntime(registry, policy=policy, approvals=approvals, audit=InMemoryAuditSink())


def cmd_run(args: argparse.Namespace) -> int:
    registry = load_registry(args.module) if args.module else _default_registry()
    try:
        arguments = json.loads(args.args) if args.args else {}
    except json.JSONDecodeError as exc:
        print(f"error: --args is not valid JSON: {exc}", file=sys.stderr)
        return 1
    if not isinstance(arguments, dict):
        print("error: --args must be a JSON object", file=sys.stderr)
        return 1

    runtime = _build_runtime(args, registry)

    if args.dry_run:
        report = runtime.dry_run(args.tool, arguments)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["decision"] and report["decision"]["effect"] == "allow" else 2

    result = runtime.run_sync(args.tool, arguments)
    print(json.dumps(result.as_dict(include_debug=args.debug), indent=2, sort_keys=True))
    return 0 if result.ok else 3


def cmd_trace(args: argparse.Namespace) -> int:
    from ghemud_agentkit.tracing import load_trace, trace_summary

    try:
        records = load_trace(args.file)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    summary = trace_summary(records)
    print(json.dumps(summary, indent=2, sort_keys=True))

    if args.invocation:
        wanted = [
            r
            for r in records
            if r.get("invocation_id") == args.invocation
            and r.get("kind") in ("event", "audit", "result")
        ]
        print(f"\nrecords for invocation {args.invocation}:")
        for record in wanted:
            print(f"  [{record['kind']}] {json.dumps(record, sort_keys=True)[:160]}")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from ghemud_agentkit.tracing import replay_trace

    registry = load_registry(args.module) if args.module else _default_registry()
    runtime = _build_runtime(args, registry)

    async def _run() -> int:
        results = await replay_trace(args.file, runtime, stop_on_error=not args.continue_on_error)
        for result in results:
            status = "OK " if result.ok else "ERR"
            detail = (
                result.content if result.ok else (result.error.message if result.error else "?")
            )
            print(f"{status} {result.tool_name}: {detail}")
        return 0 if all(r.ok for r in results) else 3

    return asyncio.run(_run())


def cmd_doctor(args: argparse.Namespace) -> int:
    from ghemud_agentkit.capabilities import BUILTIN_CAPABILITIES
    from ghemud_agentkit.schema.generation import SCHEMA_GENERATOR_VERSION

    print(f"ghemud_agentkit {__version__} (python {sys.version.split()[0]})")
    checks: list[tuple[str, bool, str]] = []

    import ghemud_agentkit

    checks.append(("core import", True, "ghemud_agentkit imports with zero required deps"))

    try:
        import pydantic

        checks.append(("pydantic extra", True, f"pydantic {pydantic.__version__} schemas enabled"))
    except ImportError:
        checks.append(
            ("pydantic extra", False, "not installed — dataclass schemas still available")
        )

    try:
        import jsonschema  # noqa: F401

        checks.append(("jsonschema extra", True, "reference cross-checks available"))
    except ImportError:
        checks.append(("jsonschema extra", False, "not installed — built-in validator in use"))

    try:
        import openai  # noqa: F401

        checks.append(("openai extra", True, "OpenAI adapter available"))
    except ImportError:
        install_hint = 'install with: pip install "ghemud-agentkit[openai]"'
        checks.append(("openai extra", False, install_hint))

    checks.append(("schema generator", True, f"v{SCHEMA_GENERATOR_VERSION}"))
    checks.append(("builtin capabilities", True, f"{len(BUILTIN_CAPABILITIES)} declared"))
    checks.append(("package path", True, str(ghemud_agentkit.__file__)))

    failed = 0
    for name, ok, note in checks:
        mark = "ok" if ok else "--"
        print(f"  [{mark:>2}] {name:<20} {note}")
    print("\noptional extras are exactly that: optional. The core runtime needs none of them.")
    return failed


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ghemud-agentkit",
        description="Ghemud AgentKit: secure, provider-agnostic tool runtime for AI agents",
    )
    parser.add_argument("--version", action="version", version=f"ghemud-agentkit {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--module", help="dotted path to a tools module")

    p_list = subparsers.add_parser("list", parents=[common], help="list registered tools")
    p_list.add_argument("--tags", nargs="*", help="filter by tags (all must match)")
    p_list.add_argument("--max-risk", type=int, default=None, help="risk ceiling 0-4")
    p_list.set_defaults(func=cmd_list)

    p_inspect = subparsers.add_parser("inspect", parents=[common], help="show a tool's declaration")
    p_inspect.add_argument("tool", help="tool name")
    p_inspect.add_argument("--json", action="store_true", help="model-facing discovery doc")
    p_inspect.set_defaults(func=cmd_inspect)

    p_policy = subparsers.add_parser("validate-policy", help="validate a policy JSON file")
    p_policy.add_argument("file", help="path to policy JSON")
    p_policy.set_defaults(func=cmd_validate_policy)

    run_common = argparse.ArgumentParser(add_help=False)
    run_common.add_argument("--policy", help="policy JSON file (default: DefaultPolicy)")
    run_common.add_argument("--interactive", action="store_true", help="console approval prompts")
    run_common.add_argument("--debug", action="store_true")

    p_run = subparsers.add_parser(
        "run", parents=[common, run_common], help="run a tool through the full pipeline"
    )
    p_run.add_argument("tool", help="tool name")
    p_run.add_argument("--args", help="JSON object of tool arguments")
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="validate + authorize only; never execute",
    )
    p_run.set_defaults(func=cmd_run)

    p_trace = subparsers.add_parser("trace", help="summarize a recorded trace file")
    p_trace.add_argument("file", help="trace JSONL file")
    p_trace.add_argument("--invocation", help="filter records by invocation ID")
    p_trace.set_defaults(func=cmd_trace)

    p_replay = subparsers.add_parser("replay", parents=[common, run_common], help="replay a trace")
    p_replay.add_argument("file", help="trace JSONL file with replay_input records")
    p_replay.add_argument("--continue-on-error", action="store_true")
    p_replay.set_defaults(func=cmd_replay)

    p_doctor = subparsers.add_parser("doctor", help="environment sanity check")
    p_doctor.set_defaults(func=cmd_doctor)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.WARNING,
        format="%(name)s %(levelname)s %(message)s",
    )
    try:
        exit_code: int = args.func(args)
        return exit_code
    except GhemudAgentKitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
