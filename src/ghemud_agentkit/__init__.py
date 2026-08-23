"""Ghemud AgentKit: a secure, provider-agnostic runtime for AI agent tools.

Created and maintained by Yashraj Sachin Ghemud.

Quick start::

    from ghemud_agentkit import ToolRegistry, ToolRuntime, tool

    @tool(description="Add two integers")
    def add(a: int, b: int) -> int:
        return a + b

    registry = ToolRegistry()
    registry.register(add)

    runtime = ToolRuntime(registry)
    result = await runtime.run("add", {"a": 2, "b": 3})
    assert result.content == 5

The public API is intentionally small. Everything else (policies, approvals,
audit, models, loops) is importable from its submodule but only surfaced
here once it is stable.
"""

from ghemud_agentkit._version import __version__, __version_info__
from ghemud_agentkit.approvals import (
    ApprovalDecision,
    ApprovalManager,
    ApprovalProvider,
    ApprovalRequest,
    AutoDenyProvider,
    CallbackProvider,
    InteractiveConsoleProvider,
    StaticProvider,
)
from ghemud_agentkit.audit import AuditSink, InMemoryAuditSink, JsonlFileAuditSink
from ghemud_agentkit.budgets import Budget, BudgetSet
from ghemud_agentkit.capabilities import BUILTIN_CAPABILITIES, Capability
from ghemud_agentkit.events import EventBus, EventType, InMemoryEventCollector
from ghemud_agentkit.lifecycle import InvocationState
from ghemud_agentkit.loop import AgentLoop, LoopConfig, LoopResult, StopReason
from ghemud_agentkit.middleware import InvocationGate, Middleware, MiddlewareChain
from ghemud_agentkit.models.base import (
    ModelClient,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelToolCall,
)
from ghemud_agentkit.models.fake import ScriptedModel
from ghemud_agentkit.permissions import (
    ChainedPolicy,
    DefaultPolicy,
    Effect,
    PermissionPolicy,
    PermissionRequest,
    PolicyDecision,
    PolicyRule,
    RuleBasedPolicy,
    policy_from_dict,
)
from ghemud_agentkit.registry import CompositeToolRegistry, RegistrySnapshot, ToolRegistry
from ghemud_agentkit.resilience import RetryPolicy
from ghemud_agentkit.results import FailureKind, ResultStatus, ToolResult
from ghemud_agentkit.runtime import InvocationMetadata, RuntimeConfig, ToolRuntime
from ghemud_agentkit.sandbox import (
    SANDBOX_TRUST_BOUNDARY,
    SandboxExecutor,
    SandboxRequest,
    SandboxResult,
    SubprocessSandboxExecutor,
)
from ghemud_agentkit.state import InMemoryStateStore, StateStore
from ghemud_agentkit.tools import (
    Example,
    RateLimit,
    RiskLevel,
    SideEffects,
    Tool,
    ToolContext,
    ToolSpec,
    tool,
)
from ghemud_agentkit.tracing import TraceRecorder

__all__ = [
    "BUILTIN_CAPABILITIES",
    "SANDBOX_TRUST_BOUNDARY",
    "AgentLoop",
    "ApprovalDecision",
    "ApprovalManager",
    "ApprovalProvider",
    "ApprovalRequest",
    "AuditSink",
    "AutoDenyProvider",
    "Budget",
    "BudgetSet",
    "CallbackProvider",
    "Capability",
    "ChainedPolicy",
    "CompositeToolRegistry",
    "DefaultPolicy",
    "Effect",
    "EventBus",
    "EventType",
    "Example",
    "FailureKind",
    "InMemoryAuditSink",
    "InMemoryEventCollector",
    "InMemoryStateStore",
    "InteractiveConsoleProvider",
    "InvocationGate",
    "InvocationMetadata",
    "InvocationState",
    "JsonlFileAuditSink",
    "LoopConfig",
    "LoopResult",
    "Middleware",
    "MiddlewareChain",
    "ModelClient",
    "ModelMessage",
    "ModelRequest",
    "ModelResponse",
    "ModelToolCall",
    "PermissionPolicy",
    "PermissionRequest",
    "PolicyDecision",
    "PolicyRule",
    "RateLimit",
    "RegistrySnapshot",
    "ResultStatus",
    "RetryPolicy",
    "RiskLevel",
    "RuleBasedPolicy",
    "RuntimeConfig",
    "SandboxExecutor",
    "SandboxRequest",
    "SandboxResult",
    "ScriptedModel",
    "SideEffects",
    "StateStore",
    "StaticProvider",
    "StopReason",
    "SubprocessSandboxExecutor",
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "ToolRuntime",
    "ToolSpec",
    "TraceRecorder",
    "__version__",
    "__version_info__",
    "policy_from_dict",
    "tool",
]
