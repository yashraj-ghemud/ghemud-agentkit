"""Security guards used by built-in tools and available to applications.

* :class:`PathGuard` — confines filesystem tool arguments to allowlisted
  roots, defeating ``../`` traversal and absolute-path escapes *before* any
  file operation happens.
* :func:`scan_text_for_secrets` — value-shape secret detection for *result*
  content, so a tool that accidentally reads a credentials file cannot exfil
  its contents through the model channel.

These guards are pure functions of their inputs — no I/O, no config lookup —
so their behavior is fully testable and deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from ghemud_agentkit.errors import SecurityError

__all__ = ["PathGuard", "redact_text_secrets", "scan_text_for_secrets"]


class PathGuard:
    """Jails resolved paths inside a set of allowed roots.

    Resolution uses :func:`Path.resolve` (symlinks followed) and then checks
    containment against the resolved roots — symlink-based escapes are
    caught, not just literal ``..`` strings. Checks happen on the *resolved*
    path, which is the only path that matters.
    """

    def __init__(self, roots: list[str | Path]) -> None:
        if not roots:
            raise ValueError("PathGuard requires at least one allowed root")
        self._roots = [Path(root).resolve() for root in roots]

    @property
    def roots(self) -> list[Path]:
        return list(self._roots)

    def resolve(self, user_path: str) -> Path:
        """Resolve ``user_path`` (untrusted) and enforce containment.

        Raises :class:`SecurityError` for absolute paths outside the roots,
        traversal escapes, NUL bytes, and empty input. The returned path is
        fully resolved and safe to open.
        """
        if not isinstance(user_path, str) or not user_path.strip():
            raise SecurityError("path must be a non-empty string")
        if "\\x00" in user_path or "\x00" in user_path:
            raise SecurityError("path contains NUL byte")

        candidate = PurePosixPath(user_path)
        base = candidate if candidate.is_absolute() else None
        working = Path(user_path)
        try:
            resolved = working.resolve(strict=False)
        except OSError as exc:
            raise SecurityError(f"cannot resolve path: {exc}") from exc

        if base is None:
            # Relative path: resolve against the *first* root (documented
            # behavior — relative tool paths mean "inside the workspace").
            resolved = (self._roots[0] / user_path).resolve(strict=False)

        for root in self._roots:
            try:
                resolved.relative_to(root)
                return resolved
            except ValueError:
                continue
        raise SecurityError(
            f"path {user_path!r} resolves outside allowed roots",
            context={"resolved": str(resolved), "roots": [str(r) for r in self._roots]},
        )

    def is_allowed(self, user_path: str) -> bool:
        try:
            self.resolve(user_path)
            return True
        except SecurityError:
            return False


# ---------------------------------------------------------------------------
# Result-side secret scanning
# ---------------------------------------------------------------------------

_SECRET_PATTERNS: tuple[tuple[str, str], ...] = (
    ("aws_access_key", r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    ("github_token", r"gh[pousr]_[A-Za-z0-9]{30,}"),
    ("slack_token", r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    ("private_key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ("bearer_token", r"(?i)bearer\s+[a-z0-9._~+/-]{20,}"),
    ("generic_api_key", r"(?i)(?:sk|pk|rk)-[a-z0-9]{20,}"),
    ("jwt", r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    ("email_address", r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
)


def scan_text_for_secrets(text: str) -> list[dict[str, Any]]:
    """Scan free text for secret-shaped content.

    Returns a list of findings ``{"kind": ..., "preview": ...}`` — previews
    are truncated and masked, enough to identify the *class* of leak without
    re-leaking the secret in the report itself.
    """
    import re

    findings: list[dict[str, Any]] = []
    for kind, pattern in _SECRET_PATTERNS:
        for match in re.finditer(pattern, text):
            value = match.group(0)
            findings.append(
                {
                    "kind": kind,
                    "preview": f"{value[:6]}…{value[-4:]}" if len(value) > 12 else "***",
                    "length": len(value),
                }
            )
    return findings


def redact_text_secrets(text: str) -> str:
    """Mask secret-shaped substrings in free text (result sanitization)."""
    import re

    result = text
    for _, pattern in _SECRET_PATTERNS:
        result = re.sub(
            pattern,
            lambda m: "***[redacted:" + f"{len(m.group(0))}ch" + "]***",
            result,
        )
    return result


def scan_mapping_for_secrets(value: Any) -> list[dict[str, Any]]:
    """Recursively scan JSON-able content for secrets (deep scan)."""
    findings: list[dict[str, Any]] = []
    if isinstance(value, str):
        return scan_text_for_secrets(value)
    if isinstance(value, Mapping):
        for item in value.values():
            findings.extend(scan_mapping_for_secrets(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            findings.extend(scan_mapping_for_secrets(item))
    return findings
