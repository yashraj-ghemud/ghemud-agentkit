"""Tool registries: local, namespaced, and composite.

A registry is the *discovery boundary*: what an agent can see and call. Two
invariants are enforced structurally:

1. **Name uniqueness** — registering a duplicate raises
   :class:`DuplicateToolError` unless ``replace=True`` is passed explicitly.
   "Accidentally overwrote the payment tool" is not an acceptable production
   failure mode.
2. **Snapshot immutability** — ``snapshot()`` returns a frozen mapping that
   cannot drift while a loop iteration is using it. The agent loop takes a
   snapshot per iteration so tools registered mid-flight cannot change the
   discovery surface underneath a running decision.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from ghemud_agentkit.errors import DuplicateToolError, ToolNotFoundError
from ghemud_agentkit.tools.base import Tool, ToolSpec

__all__ = ["CompositeToolRegistry", "RegistrySnapshot", "ToolRegistry"]


class ToolRegistry:
    """A thread-safe local registry of tools.

    Parameters
    ----------
    namespace:
        Optional prefix applied to every registered tool's *registered* name
        (``read_file`` → ``fs.read_file``). Namespacing composes cleanly with
        composite registries and keeps tool names globally unique when
        registries from different teams are merged.
    """

    def __init__(self, *, namespace: str | None = None) -> None:
        self._namespace = namespace
        self._tools: dict[str, Tool] = {}
        self._lock = threading.RLock()

    @property
    def namespace(self) -> str | None:
        return self._namespace

    def _qualified(self, name: str) -> str:
        if self._namespace:
            return f"{self._namespace}.{name}"
        return name

    def register(self, tool: Tool, *, replace: bool = False) -> ToolSpec:
        """Register a tool; returns its effective (qualified) spec.

        Raises
        ------
        DuplicateToolError
            If the qualified name exists and ``replace`` is False.
        ValueError
            If the tool object is malformed (missing spec).
        """
        spec = getattr(tool, "spec", None)
        if not isinstance(spec, ToolSpec):
            raise ValueError(f"tool object {tool!r} has no valid ToolSpec")

        qualified_name = self._qualified(spec.name)
        with self._lock:
            existing = self._tools.get(qualified_name)
            if existing is not None and not replace:
                raise DuplicateToolError(
                    f"tool {qualified_name!r} is already registered; pass "
                    "replace=True to intentionally replace it",
                    context={"tool": qualified_name},
                )
            if existing is not None and replace:
                # Rebind spec with the qualified name so lookups match.
                object.__setattr__(tool, "spec", _renamed_spec(spec, qualified_name))
            elif qualified_name != spec.name:
                object.__setattr__(tool, "spec", _renamed_spec(spec, qualified_name))
            self._tools[qualified_name] = tool
        return tool.spec

    def register_all(self, tools: list[Tool], *, replace: bool = False) -> None:
        for tool in tools:
            self.register(tool, replace=replace)

    def unregister(self, name: str) -> None:
        """Remove a tool by (qualified) name; missing names raise."""
        with self._lock:
            if name not in self._tools:
                raise ToolNotFoundError(f"cannot unregister unknown tool {name!r}")
            del self._tools[name]

    def get(self, name: str) -> Tool:
        """Fetch a tool by qualified name.

        Raises :class:`ToolNotFoundError` — the caller decides whether an
        unknown tool is fatal or becomes a model-visible error result (the
        agent loop does the latter).
        """
        with self._lock:
            tool = self._tools.get(name)
            if tool is None:
                raise ToolNotFoundError(
                    f"no tool named {name!r}; available: {sorted(self._tools)[:10]}…"
                    if len(self._tools) > 10
                    else f"no tool named {name!r}; available: {sorted(self._tools)}"
                )
            return tool

    def has(self, name: str) -> bool:
        with self._lock:
            return name in self._tools

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._tools)

    def specs(self) -> list[ToolSpec]:
        with self._lock:
            return [tool.spec for tool in self._tools.values()]

    def snapshot(self) -> RegistrySnapshot:
        """Frozen point-in-time view of every tool spec."""
        with self._lock:
            return RegistrySnapshot(tools=dict(self._tools))

    def filter(
        self,
        *,
        tags: set[str] | None = None,
        capability: str | None = None,
        max_risk_level: int | None = None,
        name_pattern: str | None = None,
    ) -> list[ToolSpec]:
        """Filter specs by tags / capability / risk ceiling / name substring.

        All criteria AND together. ``max_risk_level`` implements least
        privilege discovery: show the agent only what it is allowed to call.
        """
        import fnmatch

        with self._lock:
            candidates = list(self._tools.values())

        result: list[ToolSpec] = []
        for tool in candidates:
            spec = tool.spec
            if tags is not None and not tags.issubset(spec.tags):
                continue
            if capability is not None and capability not in spec.capabilities:
                continue
            if max_risk_level is not None and spec.risk_level > max_risk_level:
                continue
            if name_pattern is not None and not fnmatch.fnmatch(spec.name, name_pattern):
                continue
            result.append(spec)
        return sorted(result, key=lambda s: s.name)

    def required_capabilities(self) -> set[str]:
        """Union of all capabilities the registered tools may exercise."""
        with self._lock:
            capabilities: set[str] = set()
            for tool in self._tools.values():
                capabilities.update(tool.spec.capabilities)
            return capabilities

    def discovery_documents(
        self,
        *,
        max_risk_level: int | None = None,
    ) -> list[dict[str, Any]]:
        """Model-facing capability documents for discovery.

        This is exactly what the model provider adapters serialize into
        tool definitions — one source of truth shared by the local runtime
        and the MCP interop layer (engineering requirement 16).
        """
        return [spec.discovery_document() for spec in self.filter(max_risk_level=max_risk_level)]

    def __len__(self) -> int:
        with self._lock:
            return len(self._tools)

    def __iter__(self) -> Iterator[tuple[str, Tool]]:
        with self._lock:
            return iter(tuple(self._tools.items()))

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.has(name)


def _renamed_spec(spec: ToolSpec, new_name: str) -> ToolSpec:
    """Copy a spec with a different (qualified) name."""
    import dataclasses

    return dataclasses.replace(spec, name=new_name)


@dataclass(frozen=True)
class RegistrySnapshot:
    """Immutable view over a set of tools at a point in time."""

    tools: Mapping[str, Tool]

    def names(self) -> list[str]:
        return sorted(self.tools)

    def get(self, name: str) -> Tool:
        tool = self.tools.get(name)
        if tool is None:
            raise ToolNotFoundError(f"no tool named {name!r} in snapshot")
        return tool

    def specs(self) -> list[ToolSpec]:
        return [tool.spec for tool in self.tools.values()]

    def discovery_documents(self) -> list[dict[str, Any]]:
        return [tool.spec.discovery_document() for tool in self.tools.values()]

    def __len__(self) -> int:
        return len(self.tools)


class CompositeToolRegistry:
    """Read-mostly union of several registries with deterministic precedence.

    Lookup consults sub-registries **in declaration order**; the first hit
    wins. If two sub-registries expose the same name, that shadowing is
    surfaced by :meth:`conflicts` so operators can decide whether it is
    intentional (override) or an accident (bug).

    Composite registries are read/write-imbalanced by design: they expose
    discovery and lookup, but not registration — composing mutable registries
    invites exactly the accidental-overwrite class of failure Ghemud AgentKit
    exists to prevent.
    """

    def __init__(self, registries: list[ToolRegistry], *, name: str = "composite") -> None:
        self._registries = tuple(registries)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def registries(self) -> tuple[ToolRegistry, ...]:
        return self._registries

    def get(self, name: str) -> Tool:
        for registry in self._registries:
            if registry.has(name):
                return registry.get(name)
        raise ToolNotFoundError(f"no tool named {name!r} in composite registry {self._name!r}")

    def has(self, name: str) -> bool:
        return any(registry.has(name) for registry in self._registries)

    def names(self) -> list[str]:
        seen: dict[str, ToolRegistry] = {}
        for registry in self._registries:
            for name in registry.names():
                seen.setdefault(name, registry)
        return sorted(seen)

    def conflicts(self) -> dict[str, list[str]]:
        """Names visible in more than one sub-registry, with owners."""
        owners: dict[str, list[str]] = {}
        for registry in self._registries:
            label = registry.namespace or f"registry[{id(registry) & 0xFFFF:x}]"
            for name in registry.names():
                owners.setdefault(name, []).append(label)
        return {name: labels for name, labels in owners.items() if len(labels) > 1}

    def snapshot(self) -> RegistrySnapshot:
        merged: dict[str, Tool] = {}
        for registry in self._registries:  # first registry wins on conflict
            for name, tool in registry.snapshot().tools.items():
                merged.setdefault(name, tool)
        return RegistrySnapshot(tools=merged)

    def filter(self, **criteria: Any) -> list[ToolSpec]:
        specs: dict[str, ToolSpec] = {}
        for registry in self._registries:
            for spec in registry.filter(**criteria):
                specs.setdefault(spec.name, spec)
        return [specs[name] for name in sorted(specs)]

    def discovery_documents(self, **criteria: Any) -> list[dict[str, Any]]:
        return [spec.discovery_document() for spec in self.filter(**criteria)]

    def __len__(self) -> int:
        return len(self.names())

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.has(name)
