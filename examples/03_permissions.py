"""Permissions, risk tiers, and human approval.

Run:  python examples/03_permissions.py
"""

import asyncio

from ghemud_agentkit import (
    Effect,
    InMemoryAuditSink,
    PolicyRule,
    SideEffects,
    StaticProvider,
    ToolRegistry,
    ToolRuntime,
    tool,
)
from ghemud_agentkit.approvals import ApprovalManager
from ghemud_agentkit.tools.base import RiskLevel


@tool(description="Read a configuration value.", tags={"config"})
def get_config(key: str) -> str:
    """Get a config value."""
    return f"value-of-{key}"


@tool(
    description="Delete a user account (irreversible).",
    capabilities={"filesystem.write"},
    side_effects=SideEffects(writes_fs=True),
    risk_level=RiskLevel.CRITICAL,
)
def delete_account(user_id: str) -> str:
    """Delete an account. Never actually runs in this example."""
    return f"deleted {user_id}"  # pragma: no cover


async def main() -> None:
    registry = ToolRegistry()
    registry.register(get_config)
    registry.register(delete_account)

    # A realistic policy: reads are allowed, deletes need a human, and an
    # explicit rule carves out one tool that is always denied.
    from ghemud_agentkit import DefaultPolicy

    policy = DefaultPolicy(
        rules=[
            PolicyRule(
                name="allow-config-reads",
                effect=Effect.ALLOW,
                tools=["get_config"],
                reason="reads are safe",
            ),
            PolicyRule(
                name="never-delete-accounts",
                effect=Effect.DENY,
                tools=["delete_account"],
                reason="account deletion is handled by the admin console only",
            ),
        ]
    )

    # Approvals: a static provider standing in for your helpdesk/webhook.
    approvals = ApprovalManager(StaticProvider(approved=True, decided_by="oncall"))

    runtime = ToolRuntime(registry, policy=policy, approvals=approvals, audit=InMemoryAuditSink())

    print("dry-run get_config:", runtime.dry_run("get_config", {"key": "theme"}))
    print("dry-run delete_account:", runtime.dry_run("delete_account", {"user_id": "u1"}))

    ok = await runtime.run("get_config", {"key": "theme"})
    print("get_config ->", ok.content)

    denied = await runtime.run("delete_account", {"user_id": "u1"})
    print("delete_account ->", denied.error.kind.value, "|", denied.error.message)

    # The audit trail records both decisions, hash-chained.
    for record in runtime.audit_sink.records:
        print(f"  audit: {record.tool:<16} {record.policy_decision:<6} -> {record.result_status}")


if __name__ == "__main__":
    asyncio.run(main())
