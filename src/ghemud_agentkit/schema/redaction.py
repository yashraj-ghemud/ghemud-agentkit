"""Mandatory secret redaction for all emitted telemetry.

Every structured event, audit record, and log line passes through this module.
Redaction is *not* configurable off: an agent runtime that can be talked into
logging an API key is an exfiltration channel, so the default posture is
"redact first, ask questions never" (the ``reveal`` tool for operators is a
debugger attachment, not a log level).

Detection strategy (union of):

1. **Field-name heuristics** — ``password``, ``token``, ``secret``,
   ``api_key``, ``authorization``, ``credential``, ``private_key``, and
   suffixed/prefixed variants (``refresh_token``, ``token_type`` is allowed
   through as non-sensitive metadata).
2. **Explicit declarations** — tool authors mark parameters with
   ``Annotated[str, {"secret": True}]`` or list them in
   ``ToolSpec.secret_fields``.
3. **Value-shape heuristics** — strings that *look like* credentials (Bearer
   tokens, PEM blocks, AWS-style access keys) are masked in free-text
   content such as human-readable result text.

Redacted values are replaced with ``"[redacted:<sha256[:8]>]"`` — a stable
digest prefix that lets operators correlate "the same secret" across records
without learning the secret itself.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any

__all__ = [
    "REDACTED",
    "is_secret_field_name",
    "redact_mapping",
    "redact_text",
    "redact_value",
]

REDACTED = "[redacted]"

_SECRET_NAME_RE = re.compile(
    r"(?i)("
    r"pass(word|phrase)?"
    r"|secrets?"
    r"|(api|access|auth|refresh|session|bearer|csrf|private|public)?[_-]?tokens?"
    r"|api[_-]?key"
    r"|authorization"
    r"|credentials?"
    r"|private[_-]?key"
    r"|client[_-]?secret"
    r"|cookies?"
    r")$"
)

# Field names that match the secret pattern but are public metadata.
_NAME_ALLOWLIST = frozenset(
    {
        "token_type",
        "token_count",
        "token_usage",
        "public_token_id",
        "key_id",
        "algorithm",
    }
)

# Value shapes that indicate a secret even in free text.
_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bearer tokens: keep the scheme word, mask the credential part only.
    re.compile(r"(?i)(bearer\s+)([a-z0-9._~+/-]{16,})"),
    # Full PEM blocks (header through footer), not just the header line.
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(?:sk|pk|rk)-[a-z0-9]{20,}"),  # common provider key prefixes
    re.compile(r"(?i)aws_access_key_id\s*=\s*[A-Z0-9]{16,}"),
    re.compile(r"(?i)gh[pousr]_[A-Za-z0-9]{30,}"),  # GitHub tokens
    re.compile(r"(?i)xox[baprs]-[A-Za-z0-9-]{10,}"),  # Slack tokens
)


def is_secret_field_name(name: str) -> bool:
    """Return True if a field *name* marks it as sensitive."""
    if name.lower() in _NAME_ALLOWLIST:
        return False
    return bool(_SECRET_NAME_RE.match(name.strip()))


def redact_value(value: Any, *, max_length: int = 512) -> Any:
    """Recursively redact secrets from a JSON-able structure.

    Keys matching the secret heuristics are masked regardless of depth. For
    strings, only the secret-looking portions are masked (see
    :func:`redact_text`); non-string leaves pass through unchanged.
    """
    return _redact_any(value, None, max_length, depth=0)


def redact_mapping(
    mapping: Mapping[str, Any],
    *,
    secret_fields: set[str] | frozenset[str] = frozenset(),
    max_length: int = 512,
) -> dict[str, Any]:
    """Redact a flat or nested argument mapping.

    ``secret_fields`` are explicit field names declared by the tool author;
    they are redacted even if their names do not match the heuristics.
    """
    redacted = _redact_any(
        dict(mapping), None, max_length, depth=0, extra_secrets=set(secret_fields)
    )
    return dict(redacted) if isinstance(redacted, dict) else {"value": redacted}


def redact_text(text: str, *, max_length: int = 4096) -> str:
    """Mask secret-shaped substrings inside free text."""
    result = text
    for pattern in _VALUE_PATTERNS:
        if pattern.groups >= 2:
            # Keep non-secret prefix groups (e.g. the "Bearer" scheme word).
            result = pattern.sub(lambda m: m.group(1) + _digest_mask(m.group(2)), result)
        else:
            result = pattern.sub(lambda m: _digest_mask(m.group(0)), result)
    return result[:max_length] + ("…" if len(result) > max_length else "")


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

_MAX_REDACTION_DEPTH = 16


def _redact_any(
    value: Any,
    key: str | None,
    max_length: int,
    depth: int,
    extra_secrets: set[str] | None = None,
) -> Any:
    if depth > _MAX_REDACTION_DEPTH:
        return REDACTED
    if key is not None and ((extra_secrets and key in extra_secrets) or is_secret_field_name(key)):
        return _digest_mask(value)
    if isinstance(value, str):
        return redact_text(value, max_length=max_length)
    if isinstance(value, Mapping):
        return {
            str(k): _redact_any(v, str(k), max_length, depth + 1, extra_secrets)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _redact_any(
                v, key=None, max_length=max_length, depth=depth + 1, extra_secrets=extra_secrets
            )
            for v in value
        ]
    return value


def _digest_mask(value: Any) -> str:
    """Produce a stable, correlation-friendly mask for a secret value."""
    if value is None or isinstance(value, (bool, int, float)):
        return REDACTED
    as_text = value if isinstance(value, str) else repr(value)
    digest = hashlib.sha256(as_text.encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"[redacted:{digest}]"
