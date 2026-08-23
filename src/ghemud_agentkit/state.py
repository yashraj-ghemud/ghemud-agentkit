"""State: short-lived invocation state and optional agent memory.

Two clearly separated stores:

* **Invocation state** — created per invocation, dies with it. Tools use it
  to stash working data (``ctx.state``) without smuggling hidden parameters
  through the model.
* **Agent memory** — an optional, explicitly constructed store an
  application wires in. Ghemud AgentKit core never touches it automatically: a
  vector database or LLM memory system does not belong in the runtime core,
  and forcing one in would couple the security boundary to a storage engine.

Both implement the same tiny :class:`StateStore` interface, so a test can
swap an :class:`InMemoryStateStore` for a dict-backed snapshot and reproduce
a run exactly (serialization support is mandatory for reproducibility).
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping
from typing import Any, Protocol

from ghemud_agentkit.errors import StateError

__all__ = ["InMemoryStateStore", "NamespacedStateView", "StateStore"]


class StateStore(Protocol):
    """Minimal key-value state contract (sync — state ops must be fast)."""

    def get(self, key: str, default: Any = None) -> Any: ...

    def set(self, key: str, value: Any) -> None: ...

    def delete(self, key: str) -> None: ...

    def keys(self) -> list[str]: ...

    def snapshot(self) -> dict[str, Any]: ...


class InMemoryStateStore:
    """Thread-safe dict-backed store with snapshot round-tripping.

    Values must be JSON-able to survive ``snapshot()/restore()`` — enforced
    at ``set`` time by attempting a JSON round-trip. Failing early beats
    discovering unserializable state during a crash investigation.
    """

    def __init__(self, initial: Mapping[str, Any] | None = None) -> None:
        self._data: dict[str, Any] = {}
        self._lock = threading.RLock()
        for key, value in (initial or {}).items():
            self.set(key, value)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        import json

        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise StateError(
                f"state value for key {key!r} is not JSON-serializable: {exc}"
            ) from exc
        with self._lock:
            self._data[key] = value

    def delete(self, key: str) -> None:
        with self._lock:
            if key not in self._data:
                raise StateError(f"no state key {key!r} to delete")
            del self._data[key]

    def keys(self) -> list[str]:
        with self._lock:
            return sorted(self._data)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            import json

            # Round-trip to guarantee the snapshot is a deep, plain-data copy.
            snap: dict[str, Any] = json.loads(json.dumps(self._data))
            return snap

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        """Replace contents with a snapshot produced by ``snapshot()``."""
        with self._lock:
            self._data = dict(snapshot)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._data


class NamespacedStateView:
    """A prefixed view over a backing store, used for invocation-scoped state.

    Writes through to the parent (so a runtime-level observer sees
    everything) while reads only see the namespace — a tool cannot enumerate
    another invocation's keys.
    """

    def __init__(self, backing: StateStore, namespace: str) -> None:
        self._backing = backing
        self._prefix = f"{namespace}:"

    def _k(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def get(self, key: str, default: Any = None) -> Any:
        return self._backing.get(self._k(key), default)

    def set(self, key: str, value: Any) -> None:
        self._backing.set(self._k(key), value)

    def delete(self, key: str) -> None:
        self._backing.delete(self._k(key))

    def keys(self) -> list[str]:
        prefix = self._prefix
        return [key[len(prefix) :] for key in self._backing.keys() if key.startswith(prefix)]  # noqa: SIM118

    def snapshot(self) -> dict[str, Any]:
        return {key: self.get(key) for key in self.keys()}
