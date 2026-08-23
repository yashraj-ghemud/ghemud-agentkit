# Changelog

All notable changes to Ghemud AgentKit are documented in this file. The project follows semantic versioning.

## 0.1.0 (2026-08-23)

First public release by **Yashraj Sachin Ghemud**.

### Core
- `@tool` decorator + class-based Tool API with schema inference from type
  hints (primitives, Literal/Enum, containers, dataclasses, optional pydantic);
  fail-closed on unsupported annotations.
- Deterministic JSON Schema generation with canonical serialization and
  schema digests (discovery == enforcement, provable).
- Built-in zero-dependency argument validator: closed schemas, size/depth/
  item/string limits, NaN/Infinity rejection, JSON-pointer error paths.
- Registry: namespaced, composite (first-match + conflict detection),
  immutable snapshots, capability discovery, risk-filtered discovery docs.
- Invocation lifecycle state machine with validated transitions and
  structured events under stable, time-sortable invocation IDs.

### Security
- Capability-based permission policies (allow/deny/approval, risk tiers,
  most-restrictive-wins composition, JSON policy files + CLI validation).
- Human approval flow with TTL'd requests AND TTL'd decisions; auto-deny
  for non-interactive runtimes; provider interface (console/callback/static).
- Mandatory emission-time secret redaction (name heuristics + declarations +
  value-shape scanning) across events, audit, results, and error messages.
- Tamper-evident hash-chained audit trail with optional HMAC signing,
  JSONL file sink, and chain verification.
- Security test suite: prompt-injection args, type confusion, path traversal
  (incl. symlink), command injection, secret exfiltration, oversized
  payloads, budget bypass, retry-resurrection of denied calls.
- PathGuard jail, safe AST math evaluator, secret-shape result scanning.
- Sandbox boundary: `SandboxExecutor` interface + `SubprocessSandboxExecutor`
  (hard timeout kills, process-group kill) with documented trust boundary.

### Runtime
- Full pipeline: lookup → validate → authorize → middleware → approve →
  reserve → execute → normalize → audit.
- Bounded exponential backoff with full jitter; retries only for
  idempotent/retryable tools; failure classification.
- Time/cost/tool-call budgets with atomic reserve/commit/release.
- Per-tool + global concurrency limits; token-bucket rate limits.
- Graceful shutdown with drain reporting (nothing silently abandoned).
- Middleware hooks (before/after, onion ordering, veto → denial flow).

### Agents
- Provider-neutral model interface; deterministic Scripted/Static/Flaky
  fake models; OpenAI adapter (optional extra).
- Agent loop: parallel tool calls, deterministic result ordering, eight
  explicit stop conditions, cancellation racing model calls.
- Streaming tool results as an extension (async iterators aggregate for
  non-streaming consumers; `run_stream` for streaming consumers).

### Tooling
- CLI: list / inspect / validate-policy / run (+ --dry-run) / trace / replay
  / doctor. `run` always applies the full pipeline.
- MCP interop adapter (optional extra) with schema consistency via
  discovery-document digests.
- Trace recording + replay (JSONL, redacted at emission).
