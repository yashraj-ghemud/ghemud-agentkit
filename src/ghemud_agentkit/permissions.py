"""Capability-based permission policies.

The permission model answers one question, **before** any side effect starts:
*may this actor, through this tool, exercise these capabilities?*

Decisions are three-valued:

* :attr:`Effect.ALLOW` — proceed without interruption;
* :attr:`Effect.DENY` — refuse; fatal for the invocation, never retried;
* :attr:`Effect.APPROVAL_REQUIRED` — proceed only after a human decision.

Semantics follow the principle **deny > approval > allow**: when multiple
policies or rules disagree, the most restrictive decision wins. This is the
opposite of "union of allows", and that is deliberate — a permission system
where adding a second granting rule silently bypasses a first restricting
rule is not a permission system.

The default policy (:class:`DefaultPolicy`) is conservative:

* risk level safe/low → allow,
* medium → approval required,
* high/critical → deny unless an explicit rule allows it.

Policies serialize to/from JSON so the CLI can validate policy files before
deployment (``ghemud-agentkit validate-policy``).
"""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "ChainedPolicy",
    "DefaultPolicy",
    "Effect",
    "PermissionPolicy",
    "PermissionRequest",
    "PolicyDecision",
    "PolicyRule",
    "RuleBasedPolicy",
    "policy_from_dict",
]


class Effect:
    """The three possible policy effects."""

    ALLOW = "allow"
    DENY = "deny"
    APPROVAL_REQUIRED = "approval_required"

    @classmethod
    def all(cls) -> tuple[str, ...]:
        return (cls.ALLOW, cls.DENY, cls.APPROVAL_REQUIRED)


_EFFECT_PRECEDENCE = {Effect.DENY: 3, Effect.APPROVAL_REQUIRED: 2, Effect.ALLOW: 1}


@dataclass(frozen=True)
class PolicyDecision:
    """Outcome of policy evaluation for one invocation."""

    effect: str  # one of Effect.*
    reason: str
    matched_rule: str | None = None

    @property
    def allowed(self) -> bool:
        return self.effect == Effect.ALLOW

    @property
    def denied(self) -> bool:
        return self.effect == Effect.DENY

    @property
    def requires_approval(self) -> bool:
        return self.effect == Effect.APPROVAL_REQUIRED

    def as_dict(self) -> dict[str, Any]:
        return {
            "effect": self.effect,
            "reason": self.reason,
            "matched_rule": self.matched_rule,
        }


@dataclass(frozen=True)
class PermissionRequest:
    """Everything a policy may consider when deciding.

    ``arguments`` is the *redacted* view: policies see field shapes, not
    secrets. A policy that needs the raw secret to decide is a policy that
    has already failed its design review.
    """

    tool_name: str
    capabilities: frozenset[str]
    arguments: Mapping[str, Any]
    risk_level: int
    tags: frozenset[str]
    actor_id: str | None = None
    agent_id: str | None = None
    invocation_id: str | None = None
    side_effects: Mapping[str, bool] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "capabilities": sorted(self.capabilities),
            "arguments": dict(self.arguments),
            "risk_level": self.risk_level,
            "tags": sorted(self.tags),
            "actor_id": self.actor_id,
            "agent_id": self.agent_id,
            "invocation_id": self.invocation_id,
        }


@runtime_checkable
class PermissionPolicy(Protocol):
    """Structural interface every policy implements."""

    def evaluate(self, request: PermissionRequest) -> PolicyDecision:
        """Decide for this request. Must be pure: no I/O, no state mutation."""
        ...


@dataclass(frozen=True)
class PolicyRule:
    """One declarative rule: match + effect.

    All matchers AND together; empty matchers match everything. ``tools``
    entries are :mod:`fnmatch` patterns (``fs.*``, ``http_*``). ``tools`` and
    ``exclude_tools`` let a rule carve out exceptions without duplicating
    every other pattern.
    """

    effect: str
    name: str
    reason: str = ""
    tools: tuple[str, ...] = ()
    exclude_tools: tuple[str, ...] = ()
    capabilities: frozenset[str] = frozenset()
    any_capability: bool = False
    tags: frozenset[str] = frozenset()
    max_risk_level: int | None = None
    min_risk_level: int | None = None

    def __post_init__(self) -> None:
        if self.effect not in Effect.all():
            raise ValueError(
                f"rule {self.name!r} has invalid effect {self.effect!r}; "
                f"expected one of {Effect.all()}"
            )

    def matches(self, request: PermissionRequest) -> bool:
        if self.tools and not any(
            fnmatch.fnmatch(request.tool_name, pattern) for pattern in self.tools
        ):
            return False
        if self.exclude_tools and any(
            fnmatch.fnmatch(request.tool_name, p) for p in self.exclude_tools
        ):
            return False
        if self.capabilities:
            if self.any_capability:
                if not self.capabilities & request.capabilities:
                    return False
            elif not self.capabilities.issubset(request.capabilities):
                return False
        if self.tags and not self.tags.issubset(request.tags):
            return False
        if self.max_risk_level is not None and request.risk_level > self.max_risk_level:
            return False
        return not (self.min_risk_level is not None and request.risk_level < self.min_risk_level)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "effect": self.effect,
            "reason": self.reason,
            "tools": list(self.tools),
            "exclude_tools": list(self.exclude_tools),
            "capabilities": sorted(self.capabilities),
            "any_capability": self.any_capability,
            "tags": sorted(self.tags),
            "max_risk_level": self.max_risk_level,
            "min_risk_level": self.min_risk_level,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PolicyRule:
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in data.items() if k in known}
        if "capabilities" in kwargs:
            kwargs["capabilities"] = frozenset(kwargs["capabilities"])
        if "tags" in kwargs:
            kwargs["tags"] = frozenset(kwargs["tags"])
        if "tools" in kwargs:
            kwargs["tools"] = tuple(kwargs["tools"])
        if "exclude_tools" in kwargs:
            kwargs["exclude_tools"] = tuple(kwargs["exclude_tools"])
        return cls(**kwargs)


class RuleBasedPolicy:
    """First-match rule policy with a fallback default effect.

    Rules are evaluated in declaration order; the first matching rule wins.
    This makes policy behavior predictable when read top-to-bottom — the way
    operators actually read policy files during an incident.
    """

    def __init__(
        self,
        rules: list[PolicyRule] | None = None,
        *,
        default: PolicyDecision | None = None,
        name: str = "rule-based",
    ) -> None:
        self._rules = list(rules or [])
        self._default = default or PolicyDecision(
            effect=Effect.DENY,
            reason="no rule matched and policy default is deny",
            matched_rule="<default>",
        )
        self.name = name

    @property
    def rules(self) -> list[PolicyRule]:
        return list(self._rules)

    def add_rule(self, rule: PolicyRule) -> None:
        self._rules.append(rule)

    def evaluate(self, request: PermissionRequest) -> PolicyDecision:
        for rule in self._rules:
            if rule.matches(request):
                return PolicyDecision(
                    effect=rule.effect,
                    reason=rule.reason or f"matched rule {rule.name!r}",
                    matched_rule=rule.name,
                )
        return self._default

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": "rule_based",
            "rules": [rule.as_dict() for rule in self._rules],
            "default": self._default.as_dict(),
        }


class DefaultPolicy(RuleBasedPolicy):
    """Ghemud AgentKit's conservative out-of-the-box policy.

    safe/low risk → allow; medium → approval; high/critical → deny. Explicit
    rules override the defaults in either direction (a rule can allow a
    high-risk tool, or require approval for a low-risk one).

    This default exists so that "pip install ghemud_agentkit; run example" is not
    "pip install ghemud_agentkit; every tool fires immediately". Operators who want
    a wider-open posture write one explicit allow rule and accept the
    documented tradeoff (engineering requirement 20).
    """

    def __init__(self, rules: list[PolicyRule] | None = None) -> None:
        from ghemud_agentkit.tools.base import RiskLevel

        super().__init__(
            rules=[],
            default=PolicyDecision(
                effect=Effect.DENY,
                reason="no explicit rule matched; high/critical tools require "
                "an explicit allow rule",
                matched_rule="<default-deny>",
            ),
            name="ghemud_agentkit.default",
        )
        # Explicit rules first (they win by first-match), then the built-in
        # conservative defaults as fallback tiers.
        self._rules = [
            *(rules or []),
            PolicyRule(
                name="default.deny-critical",
                effect=Effect.DENY,
                reason="high/critical risk tools are denied unless explicitly allowed",
                min_risk_level=RiskLevel.HIGH,
            ),
            PolicyRule(
                name="default.approval-medium",
                effect=Effect.APPROVAL_REQUIRED,
                reason="medium-risk tools require human approval by default",
                min_risk_level=RiskLevel.MEDIUM,
            ),
            PolicyRule(
                name="default.allow-low",
                effect=Effect.ALLOW,
                reason="low-risk tools are allowed by default",
            ),
        ]


class ChainedPolicy:
    """Combine policies with most-restrictive-wins semantics.

    If any policy denies → deny. Else if any requires approval → approval.
    Else allow. Chaining is how applications compose "organizational policy"
    with "per-session policy" without either being able to grant past the
    other.
    """

    def __init__(self, policies: list[PermissionPolicy], *, name: str = "chained") -> None:
        if not policies:
            raise ValueError("ChainedPolicy requires at least one policy")
        self._policies = list(policies)
        self.name = name

    def evaluate(self, request: PermissionRequest) -> PolicyDecision:
        decisions = [policy.evaluate(request) for policy in self._policies]
        for decision in decisions:
            if decision.denied:
                return decision
        for decision in decisions:
            if decision.requires_approval:
                return decision
        return decisions[0]

    @property
    def policies(self) -> list[PermissionPolicy]:
        return list(self._policies)


def policy_from_dict(data: Mapping[str, Any]) -> PermissionPolicy:
    """Parse a policy definition (CLI ``validate-policy`` input format).

    Format::

        {
          "type": "rule_based",
          "rules": [
            {"name": "allow-fs-read", "effect": "allow", "tools": ["fs.*"]},
            {"name": "approve-writes", "effect": "approval_required",
             "capabilities": ["filesystem.write"]}
          ],
          "default": {"effect": "deny", "reason": "..."}
        }

    ``"type": "default"`` produces a :class:`DefaultPolicy` seeded with the
    given rules.
    """
    policy_type = data.get("type", "rule_based")
    rules = [PolicyRule.from_dict(rule) for rule in data.get("rules", [])]
    if policy_type == "default":
        return DefaultPolicy(rules=rules)
    if policy_type in ("rule_based", "rules"):
        default = None
        if isinstance(data.get("default"), Mapping):
            raw = data["default"]
            default = PolicyDecision(
                effect=raw["effect"],
                reason=raw.get("reason", ""),
                matched_rule="<default>",
            )
        return RuleBasedPolicy(rules, default=default, name=data.get("name", "policy"))
    raise ValueError(f"unknown policy type {policy_type!r}; expected 'rule_based' or 'default'")
