# Permission Policy Guide

Policies answer one question, **before** any side effect: *may this actor, through this tool, exercise these capabilities?* This guide covers the vocabulary, the decision model, rule syntax, composition, and the default posture.

## Capabilities

Capabilities are coarse, low-cardinality grants describing *classes of side effect* — not tool names. A policy written today keeps protecting tools registered next quarter.

Built-ins: `compute.cpu`, `filesystem.read`, `filesystem.write`, `filesystem.delete`, `network.request`, `network.listen`, `process.exec`, `process.spawn`, `secrets.read`, `secrets.write`, `browser.control`, `payment.charge`, `email.send`, `memory.write`.

Custom namespaced capabilities (`mycompany.payment.charge`) are first-class: any lowercase dotted identifier works, and syntax is validated at registration.

Tools declare capabilities explicitly, and side-effect declarations imply them (`network=True` → `network.request`) so authors can't "forget" the blast radius of what they already admitted.

## Decisions and precedence

Three effects, with **most-restrictive-wins** precedence when rules or policies disagree:

```
deny > approval_required > allow
```

The opposite of "union of allows" — deliberately. A permission system where a second granting rule silently bypasses a first restricting rule is not a permission system.

## The default policy

`DefaultPolicy()` is conservative out of the box:

| Risk level | Decision |
|---|---|
| safe, low | allow |
| medium | approval required |
| high, critical | **deny** unless an explicit rule allows |

Operators who want a wider-open posture write one explicit allow rule and accept the documented tradeoff — the intent lands in the policy file, reviewable in an incident.

## Rule-based policies

```python
from ghemud_agentkit import Effect, PolicyRule, RuleBasedPolicy

policy = RuleBasedPolicy(
    rules=[
        PolicyRule(
            name="allow-fs-reads",
            effect=Effect.ALLOW,
            tools=["fs.*"],                      # fnmatch patterns
            reason="workspace reads are safe",
        ),
        PolicyRule(
            name="approve-writes",
            effect=Effect.APPROVAL_REQUIRED,
            capabilities={"filesystem.write"},    # ALL listed caps required
            exclude_tools=("healthcheck",),       # carve-outs
        ),
        PolicyRule(
            name="deny-payments",
            effect=Effect.DENY,
            any_capability=True,
            capabilities={"payment.charge", "email.send"},  # EITHER matches
        ),
        PolicyRule(
            name="high-risk-needs-approval",
            effect=Effect.APPROVAL_REQUIRED,
            min_risk_level=3,                     # risk >= HIGH
        ),
    ],
)
```

Rules evaluate **top to bottom; first match wins** — the way operators read policy files during an incident. All matchers AND together; empty matchers match everything.

## Policy files (CLI-validated)

```json
{
  "type": "rule_based",
  "rules": [
    {"name": "allow-echo", "effect": "allow", "tools": ["echo"]},
    {"name": "approve-writes", "effect": "approval_required",
     "capabilities": ["filesystem.write"]},
    {"name": "deny-rest", "effect": "deny", "tools": ["*"]}
  ]
}
```

```bash
ghemud-agentkit validate-policy policy.json   # parse + rule table + high-risk probe
ghemud-agentkit run write_note --policy policy.json --args '{...}'
```

`"type": "default"` seeds a `DefaultPolicy` with your rules taking precedence over the built-in tiers.

## Composition

```python
from ghemud_agentkit import ChainedPolicy

combined = ChainedPolicy([org_policy, session_policy])
```

Most-restrictive-wins across policies: any `deny` denies; else any `approval_required` requires approval; else allow. Compose "organizational policy" with "per-session policy" without either being able to grant past the other.

## Custom policies

Any object with `evaluate(request) -> PolicyDecision` works:

```python
class TenantQuotaPolicy:
    def __init__(self, quota):
        self.quota = quota

    def evaluate(self, request):
        if self.quota.exceeded(request.actor_id):
            return PolicyDecision(Effect.DENY, "tenant quota exceeded")
        return PolicyDecision(Effect.ALLOW, "within quota")
```

Policies must be pure — no I/O, no state mutation — because they run inside the authorization hot path. Quotas and other stateful checks belong in middleware (which can veto with `PolicyDeniedError` and lands in the same audit flow).

## What policies see

`PermissionRequest` carries: tool name, capabilities, **redacted** arguments (policies see field shapes, never secrets), risk level, tags, actor/agent IDs, and side-effect flags. A policy that needs the raw secret to decide has failed its design review.

## Evaluation point

Policies run **before** the approval gate, which runs **before** budget reservation, which runs **before** dispatch. A denied invocation has zero side effects — verified by `tests/security/test_adversarial_inputs.py::test_policy_denied_before_any_execution`, which instruments the tool callable and asserts it never ran.
