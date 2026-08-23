"""Concurrency plumbing: bounded execution, limits, rate limiting, shutdown.

Three primitives, each addressing a specific operational failure mode:

* :class:`ConcurrencyLimiter` — per-tool and global caps. Without them, a
  model emitting 40 parallel "fetch" calls becomes a self-inflicted DoS.
* :class:`TokenBucketRateLimiter` — per-tool request-rate ceilings, enforced
  *before* dispatch (a rate-limited call never starts, so no partial side
  effects).
* :class:`ExecutorPool` — a bounded thread pool for sync tools plus
  in-flight tracking, so :meth:`ExecutorPool.shutdown` can drain every
  queued and running invocation. The runtime's shutdown guarantees
  "nothing in flight is silently abandoned": it waits for running tools or
  reports them explicitly (engineering requirement 19).
"""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from ghemud_agentkit.errors import RateLimitExceededError

__all__ = ["ConcurrencyLimiter", "ExecutorPool", "TokenBucketRateLimiter"]


class ConcurrencyLimiter:
    """Per-tool and global async semaphores.

    ``global_limit`` bounds total concurrent tool executions across all
    tools; ``per_tool_limit`` (or a tool's own declaration) bounds each
    tool. Acquiring is ``async`` and cancellation-safe: a cancelled waiter
    releases nothing it did not get.
    """

    def __init__(
        self, *, global_limit: int | None = None, per_tool_limit: int | None = None
    ) -> None:
        self._global = asyncio.Semaphore(global_limit) if global_limit else None
        self._per_tool_limit = per_tool_limit
        self._per_tool: dict[str, asyncio.Semaphore] = {}
        self._creation_lock = threading.Lock()

    def _semaphore_for(
        self, tool_name: str, declared_limit: int | None
    ) -> asyncio.Semaphore | None:
        limit = declared_limit or self._per_tool_limit
        if not limit:
            return None
        with self._creation_lock:
            semaphore = self._per_tool.get(tool_name)
            if semaphore is None:
                semaphore = asyncio.Semaphore(limit)
                self._per_tool[tool_name] = semaphore
            return semaphore

    async def acquire(self, tool_name: str, *, declared_limit: int | None = None) -> _Lease:
        """Acquire both applicable slots; returns a lease that releases both."""
        tool_semaphore = self._semaphore_for(tool_name, declared_limit)
        acquired_global = False
        acquired_tool = False
        try:
            if self._global is not None:
                await self._global.acquire()
                acquired_global = True
            if tool_semaphore is not None:
                await tool_semaphore.acquire()
                acquired_tool = True
        except BaseException:
            if acquired_tool:
                tool_semaphore.release()  # type: ignore[union-attr]
            if acquired_global:
                self._global.release()  # type: ignore[union-attr]
            raise
        return _Lease(self, tool_name, acquired_global, tool_semaphore if acquired_tool else None)

    def in_flight_estimate(self) -> int:
        """Approximate count of live leases (best-effort, for observability)."""
        return self._live

    _live: int = 0


@dataclass
class _Lease:
    """RAII-style slot ownership returned by :meth:`ConcurrencyLimiter.acquire`."""

    limiter: ConcurrencyLimiter
    tool_name: str
    global_held: bool
    tool_semaphore: asyncio.Semaphore | None

    def __post_init__(self) -> None:
        self.limiter._live += 1

    def release(self) -> None:
        if self.tool_semaphore is not None:
            self.tool_semaphore.release()
        if self.global_held and self.limiter._global is not None:
            self.limiter._global.release()
        self.limiter._live -= 1
        self.tool_semaphore = None
        self.global_held = False

    async def __aenter__(self) -> _Lease:
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        self.release()


class TokenBucketRateLimiter:
    """Thread-safe token bucket: continuous refill, burst-capable.

    The bucket is local to this process. Distributed rate limiting is
    explicitly out of scope — this limiter protects the host, not the world.
    ``try_acquire`` never blocks: a rate-limited call fails fast with
    :class:`RateLimitExceededError` (retryable), so backoff handles it.
    """

    def __init__(self, *, requests_per_minute: float, burst: int = 1) -> None:
        if requests_per_minute <= 0 or burst < 1:
            raise ValueError("rate must be > 0 and burst >= 1")
        self._rate = requests_per_minute / 60.0
        self._capacity = float(burst)
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
            self._last_refill = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False

    def retry_after(self) -> float:
        """Seconds until one token is available (for Retry-After semantics)."""
        with self._lock:
            deficit = 1.0 - self._tokens
            return max(0.0, deficit / self._rate)

    def acquire_or_raise(self) -> None:
        if not self.try_acquire():
            raise RateLimitExceededError(
                f"rate limit exceeded; retry after ~{self.retry_after():.3f}s"
            )


class ExecutorPool:
    """Bounded thread pool + in-flight tracking with drain-on-shutdown.

    Installed as the event loop's default executor, so every sync tool
    offloaded via ``loop.run_in_executor(None, ...)`` lands here — one pool
    to size, monitor, and drain.
    """

    def __init__(
        self, *, max_workers: int = 16, thread_name_prefix: str = "ghemud_agentkit-tool"
    ) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix=thread_name_prefix
        )
        self._in_flight: dict[str, str] = {}  # invocation_id -> tool_name
        self._lock = threading.Lock()
        self._closed = False

    @property
    def max_workers(self) -> int:
        return self._executor._max_workers

    def track(self, invocation_id: str, tool_name: str) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("executor pool is shut down")
            self._in_flight[invocation_id] = tool_name

    def untrack(self, invocation_id: str) -> None:
        with self._lock:
            self._in_flight.pop(invocation_id, None)

    def in_flight(self) -> dict[str, str]:
        with self._lock:
            return dict(self._in_flight)

    def install(self, loop: asyncio.AbstractEventLoop) -> None:
        """Make this pool the loop's default executor."""
        loop.set_default_executor(self._executor)

    def begin_shutdown(self) -> None:
        """Mark closed and stop accepting/queuing new work (non-blocking).

        Used by the async runtime so it can poll in-flight invocations with
        ``await asyncio.sleep`` instead of blocking the event loop — a
        blocking spin would starve the very async tools it is waiting for.
        """
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def shutdown(self, *, wait: bool = True, timeout: float | None = None) -> dict[str, str]:
        """Drain the pool; returns the in-flight snapshot at close time.

        With ``wait=True`` the call blocks until running futures finish (or
        ``timeout`` elapses, if given). Any invocation still in flight at
        return time is reported — shutdown never pretends work vanished.
        """
        self.begin_shutdown()
        if wait:
            deadline = time.monotonic() + (timeout if timeout is not None else 3600)
            while self._in_flight and time.monotonic() < deadline:
                time.sleep(0.005)
        return self.in_flight()
