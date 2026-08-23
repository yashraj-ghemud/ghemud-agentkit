"""Capability-based permission vocabulary.

A *capability* is a coarse, named grant such as ``filesystem.write`` or
``process.exec``. Tools declare the capabilities they need; policies decide
whether a given actor may exercise those capabilities. Capabilities are
deliberately low-cardinality: they describe *classes of side effect*, not
individual tool names, so a policy written today keeps protecting tools that
are registered next quarter.

The vocabulary below is the canonical, built-in set. Applications may define
their own namespaced capabilities (``mycompany.payment.charge``) — the only
syntactic requirements are ``lowercase-namespace(.lowercase-name)+`` and a
reasonable length.
"""

from __future__ import annotations

import re

from ghemud_agentkit.errors import SecurityError

__all__ = [
    "BUILTIN_CAPABILITIES",
    "Capability",
    "validate_capability",
]

#: Canonical capability identifiers shipped with Ghemud AgentKit.
BUILTIN_CAPABILITIES: frozenset[str] = frozenset(
    {
        # Pure computation — no observable side effects outside the process.
        "compute.cpu",
        # Filesystem access.
        "filesystem.read",
        "filesystem.write",
        "filesystem.delete",
        # Network access.
        "network.request",
        "network.listen",
        # Process / interpreter control.
        "process.exec",
        "process.spawn",
        # Secrets & credentials.
        "secrets.read",
        "secrets.write",
        # Browser / GUI automation.
        "browser.control",
        # External side effects with financial or legal consequences.
        "payment.charge",
        "email.send",
        # Ability to persist or alter agent memory.
        "memory.write",
    }
)

_CAPABILITY_RE = re.compile(r"^[a-z][a-z0-9_-]*(\.[a-z][a-z0-9_-]*){1,3}$")

_MAX_LEN = 64


class Capability(str):
    """A validated capability identifier.

    ``Capability("filesystem.read")`` behaves exactly like a ``str`` for
    serialization and comparison, but construction validates the syntax so a
    typo like ``Filesystem.Read`` fails at registration time instead of
    silently mismatching every policy rule.
    """

    __slots__ = ()

    def __new__(cls, value: str) -> Capability:
        validate_capability(value)
        return super().__new__(cls, value)

    @property
    def namespace(self) -> str:
        """The leading namespace segment, e.g. ``filesystem``."""
        return str(self).split(".", 1)[0]


def validate_capability(value: str) -> None:
    """Raise :class:`SecurityError` if ``value`` is not a valid capability id.

    Rules: lowercase dotted identifier, 2-4 segments, each segment starting
    with a letter, total length <= 64.
    """
    if not isinstance(value, str):  # defensive: model output is untrusted
        raise SecurityError(f"capability must be a string, got {type(value).__name__}")
    if len(value) > _MAX_LEN:
        raise SecurityError(f"capability too long (>{_MAX_LEN} chars): {value[:16]}...")
    if not _CAPABILITY_RE.match(value):
        raise SecurityError(
            f"invalid capability identifier {value!r}: expected lowercase dotted name "
            "like 'filesystem.read'"
        )
