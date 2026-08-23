# Production Deployment Notes

Operational guidance for running Ghemud AgentKit in production. Read [the security model](security.md) — especially *What Ghemud AgentKit Does Not Guarantee* — first.

## Runtime topology

One `ToolRuntime` per process. The runtime owns a bounded worker pool (sync tools), a rate-limiter table, and an in-flight tracker; it is not designed to be shared across event loops or processes. For multi-worker deployments, each worker gets its own runtime — and its own local rate limits and budgets (see *Not guaranteed* #4).

## Durable audit: choose a sink

The default in-memory sink is for tests. In production, pass a durable sink:

```python
from ghemud_agentkit.audit import JsonlFileAuditSink

audit = JsonlFileAuditSink("/var/log/ghemud_agentkit/audit.jsonl", signing_key=secret)
runtime = ToolRuntime(registry, audit=audit)
```

Stronger: implement the `AuditSink` protocol over your database or an object-lock store, and stream records there. The hash chain (plus HMAC if you pass `signing_key`) makes the stored stream independently verifiable — verification survives even if the application host is compromised, as long as the key and the sink are not.

## Approvals: wire a real provider

The default `AutoDenyProvider` denies every approval-required invocation — correct for unattended processes, surprising if you expected human review. Wire your real approval flow:

```python
approvals = ApprovalManager(CallbackProvider(my_webhook_approval))
```

Tuning:
- `approval_request_ttl` — how long a request may stay pending (default 300 s);
- `ApprovalDecision.decision_ttl` — how long a granted approval is valid (default 60 s). Approvals must never silently persist forever; a decision that sat in a queue past its TTL forces re-approval.

## Budgets: set all three

```python
loop_config = LoopConfig(
    max_iterations=25,
    time_limit=300.0,
    cost_limit=5.0,        # requires adapters that report usage cost
    tool_call_limit=100,
)
```

Budgets are the anti-denial-of-wallet mechanism. Cost budgets only work if your adapter reports `UsageInfo.cost` — set per-1k pricing in the adapter constructor.

## Timeouts: know the sync-tool caveat

In-process sync tools time out *observably* (invocation resolves as `timed_out`, slots release) but the thread runs to completion. For hostile workloads, prefer:

1. async tools honoring `ctx.cancellation`,
2. subprocess execution via `SubprocessSandboxExecutor` (SIGKILL-able),
3. a container/VM-backed `SandboxExecutor` for adversarial code.

Size `executor_workers` for your worst blocking tool: zombies consume pool slots until they finish.

## Graceful shutdown

```python
report = await runtime.shutdown()
if report["still_running_after_drain"]:
    log.warning("tools still running after drain: %s", report["still_running_after_drain"])
```

Shutdown cancels cooperative handles, drains for `RuntimeConfig.shutdown_timeout` seconds (yielding to the event loop — it does not starve async tools), then reports anything still in flight by name. Nothing is silently abandoned; report and alert on the leftovers.

## Observability

- Subscribe a `LoggingEventSubscriber` to bridge events into your log pipeline.
- `InMemoryEventCollector` is retention-bounded — for production, write a subscriber that ships events to your APM/OTel pipeline.
- `include_debug_events=True` adds error details to failure events (redacted) — useful in staging, consider the noise in production.

## Policy as configuration

Keep policy in versioned JSON files, validated in CI:

```bash
ghemud-agentkit validate-policy policies/prod.json
```

`ChainedPolicy([org_policy, per_session_policy])` composes without either granting past the other — most-restrictive-wins.

## Scaling limits (process-local, by design)

| Mechanism | Scope |
|---|---|
| concurrency caps | process |
| token-bucket rate limits | process |
| budgets (time/cost/calls) | per loop instance |
| audit hash chain | per sink |

Cross-process enforcement belongs to your infrastructure (API gateway, service mesh, database quotas). Ghemud AgentKit keeps each process honest; it does not pretend ten replicas share one budget.

## Compatibility policy

Semantic versioning. The public API is everything in `from ghemud_agentkit import ...` plus documented submodules. Underscore-prefixed modules/names are internal and may change at any patch release. Python 3.10–3.13.
