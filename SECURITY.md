# Security Policy

## Supported versions

Only the latest published release receives security fixes.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Instead, use the
repository's private security-advisory workflow and include a minimal
reproduction, affected version, and impact assessment. Do not include secrets,
access tokens, or private data.

Yashraj Sachin Ghemud will assess valid reports and coordinate a fix or mitigation.

## Scope

In scope: the Ghemud AgentKit runtime, schema generation/validation, permission
system, approval flow, audit trail, and adapters shipped in this repository.

Out of scope: vulnerabilities in provider SDKs, model alignment behavior,
and deployments that disable documented safeguards. Ghemud AgentKit is an
application-layer control and does not replace operating-system isolation,
secret management, identity and access management, or network controls.
