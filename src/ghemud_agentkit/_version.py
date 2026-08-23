"""Single authoritative source for the Ghemud AgentKit package version.

Every other module (and the build backend via ``[tool.hatch.version]``) reads
the version from here so there is exactly one place to bump it.
"""

from __future__ import annotations

__version__ = "0.1.0"

#: Public compatibility surface, following semver-2.0.0.
__version_info__ = tuple(int(part) for part in __version__.split(".")[:3])
