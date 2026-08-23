# Security Model

Ghemud AgentKit's security architecture answers one question: **what stands between a model's decision and a real-world side effect?** This document defines the trust boundaries, the layers, and — critically — what Ghemud AgentKit does *not* guarantee.

## The core threat model

The standing assumption: **model output is adversarial input, even when the application trusts the model.**

A model can be manipulated through prompt injection in tool results, retrieved documents, or user messages. An Ghemud AgentKit deployment therefore treats every field of a model-produced tool call — the tool name, the argument names, the argument values — exactly like an HTTP request body from the public internet:

| HTTP request handling | Ghemud AgentKit equivalent |
|---|---|
| route must exist | tool must be in the registry |
| body validated against schema | arguments validated against JSON Schema (closed schemas, size/depth/item limits) |
| authz before handler runs | policy evaluated **before** any side effect |
| 401/403/422, never a traceback | normalized `ErrorInfo` with failure kinds, never raw tracebacks |
| request logging with PII scrubbing | mandatory secret redaction in every event/audit/result |

The security test suite (`tests/security/`) encodes this posture as executable assertions: prompt-injection argument payloads, type confusion, path traversal, command injection, secret exfiltration via logs/results/errors, oversized payloads, and budget bypass attempts.

## Trust boundaries

### Boundary 1: Model → Runtime (untrusted)

Everything the model emits is untrusted. The runtime re-derives every decision from its own state: tool existence (registry), argument validity (schema), permission (policy), approval status (TTL'd decision), and budget headroom (atomic reservation). The model cannot grant itself anything — it can only *request*.

### Boundary 2: Runtime → Tool (validated, authorized)

Tools receive only schema-valid, policy-approved keyword arguments. Tools may additionally receive a `ToolContext` (cancellation, scoped state, deadline) injected by the runtime — never model-visible.

**Author trust boundary**: the runtime believes a tool's *declarations* (capabilities, side effects, idempotency). A tool that marks a network call `pure` is lying, and the runtime cannot detect that lie. Tool authors are trusted code; reviews should verify declarations the same way they verify code.

### Boundary 3: Runtime → Model (projection)

What flows back to the model is a *projection* (`ToolResult.for_model()`): status, redacted content, sanitized error class + message. Raw tracebacks, internal metadata, and secret-shaped values never cross this boundary by default.

### Boundary 4: Sandbox (delegated, optional)

The core library **does not sandbox arbitrary Python code in the interpreter** — see below. Process execution delegates to a `SandboxExecutor`; which implementation you choose determines the strength of this boundary.

## The layer model (outside → in)

1. **Validation** — closed schemas; unknown fields rejected; size/depth/item/string limits enforced before recursive validation; NaN/Infinity rejected.
2. **Policy** — capability-based, deny > approval > allow precedence, evaluated before approval and execution. Policy denials are never retryable.
3. **Approval** — TTL'd requests *and* TTL'd decisions; auto-deny when no human is present; decisions expire if they sit in queues.
4. **Budgets** — time/cost/tool-call ceilings with atomic reserve-before-dispatch; exhaustion prevents work rather than reporting it.
5. **Concurrency + rate limits** — per-tool and global caps; token-bucket rate limits that fail fast before dispatch.
6. **Execution** — timeouts (best-effort for sync tools, hard via subprocess sandbox), bounded backoff retries only for idempotent/retryable tools.
7. **Telemetry hygiene** — emission-time redaction in events, audit args digested from the *redacted* view, HMAC-signable hash-chained audit trail.
8. **Sandbox** — the innermost layer for process/code execution, delegated to your infrastructure.

No layer assumes the previous one succeeded. Defense in depth is the point: a policy bug is still bounded by validation; a validation gap is still bounded by policy; both are still visible in the audit trail.

## Secrets

Three redaction mechanisms, all mandatory-on:

1. **Field-name heuristics** — `password`, `api_key`, `token`, `secret`, `credential`, `cookie`, … matched at any nesting depth in events and audit records.
2. **Explicit declarations** — `Annotated[str, {"secret": True}]` or `ToolSpec.secret_fields`.
3. **Value-shape scanning** — Bearer tokens, PEM blocks, AWS/GitHub/Slack key formats, JWTs are masked even in free text (tool results, error messages).

Redacted values become `[redacted:<digest8>]` — a stable correlation handle that never reveals the secret. There is no configuration flag that disables redaction; that is deliberate.

## Sync-tool timeouts — the honest limitation

Python cannot kill a thread. When a synchronous tool is offloaded to the bounded worker pool and exceeds its timeout, Ghemud AgentKit *stops waiting*: the invocation resolves as `timed_out`, slots are released, the audit records it — but the thread itself runs to completion. Consequences:

- worker-pool capacity can be consumed by zombie tools (bounded by pool size),
- side effects may still complete after the timeout is reported.

Mitigations, in order of strength:
1. make the tool async and honor `ctx.cancellation`,
2. check `ctx.cancellation.raise_if_cancelled()` in long loops inside sync tools,
3. move the work into a subprocess sandbox where SIGKILL works (`SubprocessSandboxExecutor`).

## What Ghemud AgentKit Does Not Guarantee

Read this section before production. Ghemud AgentKit is a runtime boundary, not a security panacea.

1. **No interpreter-level sandboxing.** Ghemud AgentKit will not contain arbitrary Python executed in-process. Threads share memory; every "in-process sandbox" is escapable. Untrusted *code* must run in a container/VM/service you control, behind a `SandboxExecutor`. `SubprocessSandboxExecutor` provides crash isolation and hard timeout kills — *not* containment.

2. **No model alignment.** Ghemud AgentKit does not make the model smarter, honest, or resistant to injection. It guarantees that a manipulated model still cannot reach a side effect the policy denies. Prompt-injection *content* still flows through results — sanitize what you show the model at the application layer.

3. **No protection against lying tool declarations.** If a tool declares `pure` but exfiltrates data, the permission system sees a pure tool. Declarations are author statements, not runtime-verified facts.

4. **No distributed guarantees.** Rate limits, budgets, and concurrency caps are process-local. Ten replicas = ten independent limits. Distributed enforcement is your infrastructure's job.

5. **No secret redaction perfection.** Heuristic redaction catches well-shaped secrets and well-named fields. A base64-encoded credential in a field named `blob` will pass. Declare secrets explicitly when you know them.

6. **No audit trail that survives a compromised host.** The hash chain detects editing *within* the stream it can see. An attacker with the sink (and, without signing, the key) can rewrite history. Stream to append-only storage; sign with `signing_key`; keep the key off the host.

7. **No hard timeout for in-process sync tools** (see above).

8. **No protection for data the model legitimately reads.** A tool allowed to read a file will return its contents (modulo secret-shape scanning). Authorization is about *capability*, not content judgment.

## Reporting

Security issues: see `SECURITY.md`. Please do not open public issues for vulnerabilities.
