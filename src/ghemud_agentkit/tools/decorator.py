"""The ``@tool`` decorator and function-backed tool implementation.

Schema inference happens here: type hints are converted to a JSON Schema at
*decoration* time — not per call — so a tool with an unsupported annotation
fails at import/registration time, loudly, instead of at 3 a.m. in production
when a model sends a malformed payload.

Convenience derivations (each overridable, each logged):

* **capabilities** — side-effect declarations imply capabilities
  (``network=True`` implies ``network.request``) so authors cannot forget to
  declare the blast radius of what they already admitted to.
* **risk level** — derived from side effects when not explicit
  (pure → safe, writes → medium/high, external → high).
* **idempotency** — pure tools default to idempotent.
* **secret fields** — ``Annotated[str, {"secret": True}]`` markers are
  collected into ``ToolSpec.secret_fields``.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import re
from collections.abc import Callable
from typing import Any, TypeVar, overload

from ghemud_agentkit.capabilities import Capability
from ghemud_agentkit.errors import SchemaGenerationError
from ghemud_agentkit.schema.generation import generate_schema, schema_for_callable
from ghemud_agentkit.tools.base import (
    CONTEXT_PARAM_NAMES,
    Example,
    RateLimit,
    RiskLevel,
    SideEffects,
    Tool,
    ToolContext,
    ToolSpec,
    validate_tool_name,
)

__all__ = ["FunctionTool", "tool"]

logger = logging.getLogger("ghemud_agentkit.tools")

F = TypeVar("F", bound=Callable[..., Any])

_WHITESPACE_RUN = re.compile(r"\s+")

#: side-effect flag -> implied capability
_SIDE_EFFECT_CAPABILITIES: dict[str, str] = {
    "reads_fs": "filesystem.read",
    "writes_fs": "filesystem.write",
    "network": "network.request",
    "spawns_processes": "process.exec",
    "reads_secrets": "secrets.read",
    "external": "network.request",
}


def _first_docstring_paragraph(func: Callable[..., Any]) -> str:
    doc = inspect.getdoc(func)
    if not doc:
        return ""
    paragraphs = doc.split("\n\n")
    summary = paragraphs[0]
    return _WHITESPACE_RUN.sub(" ", summary).strip()


def _derive_risk_level(side_effects: SideEffects) -> int:
    if side_effects.is_pure:
        return RiskLevel.SAFE
    if side_effects.external or side_effects.spawns_processes:
        return RiskLevel.HIGH
    if side_effects.writes_fs or side_effects.reads_secrets:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def _collect_secret_fields(func: Callable[..., Any]) -> frozenset[str]:
    from typing import get_type_hints

    try:
        hints = get_type_hints(func, include_extras=True)
    except Exception:  # pragma: no cover - malformed hints fail loudly later
        return frozenset()
    secret_fields: set[str] = set()
    for name, annotation in hints.items():
        metadata = getattr(annotation, "__metadata__", ())
        for meta in metadata:
            if isinstance(meta, dict) and meta.get("secret") is True:
                secret_fields.add(name)
    return frozenset(secret_fields)


def _normalize_name(func: Callable[..., Any], explicit: str | None) -> str:
    name = explicit or func.__name__.lower()
    return name


@overload
def tool(func: F) -> FunctionTool: ...


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    tags: frozenset[str] | set[str] | tuple[str, ...] = (),
    capabilities: frozenset[str] | set[str] | tuple[str, ...] = (),
    side_effects: SideEffects | None = None,
    risk_level: int | None = None,
    timeout: float | None = None,
    idempotent: bool | None = None,
    retryable: bool = False,
    rate_limit: RateLimit | None = None,
    examples: tuple[Example, ...] = (),
    version: str = "1.0.0",
    author: str | None = None,
    args_schema: dict[str, Any] | None = None,
    returns_schema: dict[str, Any] | None = None,
    secret_fields: frozenset[str] | set[str] | tuple[str, ...] = (),
    pure: bool | None = None,
) -> Callable[[F], FunctionTool]: ...


def tool(
    func: F | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    tags: frozenset[str] | set[str] | tuple[str, ...] = (),
    capabilities: frozenset[str] | set[str] | tuple[str, ...] = (),
    side_effects: SideEffects | None = None,
    risk_level: int | None = None,
    timeout: float | None = None,
    idempotent: bool | None = None,
    retryable: bool = False,
    rate_limit: RateLimit | None = None,
    examples: tuple[Example, ...] = (),
    version: str = "1.0.0",
    author: str | None = None,
    args_schema: dict[str, Any] | None = None,
    returns_schema: dict[str, Any] | None = None,
    secret_fields: frozenset[str] | set[str] | tuple[str, ...] = (),
    pure: bool | None = None,
) -> FunctionTool | Callable[[F], FunctionTool]:
    """Turn a typed function into an Ghemud AgentKit tool.

    Usable bare (``@tool``) or configured (``@tool(timeout=5)``).

    See :mod:`ghemud_agentkit.tools.base` for the declaration semantics and
    :mod:`ghemud_agentkit.schema.generation` for the supported annotation set.
    """

    def decorate(func: Callable[..., Any]) -> FunctionTool:
        resolved_name = _normalize_name(func, name)
        validate_tool_name(resolved_name)

        takes_ctx, declared_secret_fields = _analyze_signature(func)

        resolved_side_effects = SideEffects() if pure is True else (side_effects or SideEffects())
        if pure is True and side_effects is not None and any(side_effects.as_dict().values()):
            raise ValueError(
                f"tool {resolved_name!r} declares both pure=True and non-trivial "
                "side_effects; pick one"
            )

        resolved_capabilities: set[str] = {Capability(c) for c in capabilities}
        for flag, implied in _SIDE_EFFECT_CAPABILITIES.items():
            if getattr(resolved_side_effects, flag):
                if implied not in resolved_capabilities:
                    logger.debug(
                        "tool %s: implied capability %s from side effect %s",
                        resolved_name,
                        implied,
                        flag,
                    )
                resolved_capabilities.add(implied)

        resolved_risk = (
            risk_level if risk_level is not None else _derive_risk_level(resolved_side_effects)
        )

        resolved_idempotent: bool
        if idempotent is not None:
            resolved_idempotent = idempotent
        else:
            resolved_idempotent = resolved_side_effects.is_pure

        try:
            schema = (
                args_schema
                if args_schema is not None
                else schema_for_callable(func, skip_first=takes_ctx)
            )
        except Exception as exc:
            raise SchemaGenerationError(
                f"failed to generate schema for tool {resolved_name!r}: {exc}"
            ) from exc

        resolved_returns = returns_schema
        if resolved_returns is None:
            return_annotation = inspect.signature(func).return_annotation
            if return_annotation not in (inspect.Signature.empty, None):
                try:
                    resolved_returns = generate_schema(return_annotation)
                except Exception:
                    resolved_returns = None  # return schemas are best-effort

        resolved_description = description or _first_docstring_paragraph(func)
        if not resolved_description:
            logger.warning(
                "tool %r has no description; discovery output will be less useful "
                "for models. Add a docstring or description=...",
                resolved_name,
            )

        spec = ToolSpec(
            name=resolved_name,
            description=resolved_description,
            args_schema=schema,
            returns_schema=resolved_returns,
            tags=frozenset(tags),
            capabilities=frozenset(resolved_capabilities),
            side_effects=resolved_side_effects,
            risk_level=resolved_risk,
            timeout=timeout,
            idempotent=resolved_idempotent,
            retryable=retryable,
            rate_limit=rate_limit,
            examples=tuple(examples),
            version=version,
            secret_fields=frozenset(set(secret_fields) | set(declared_secret_fields)),
            author=author,
        )
        return FunctionTool(func, spec, takes_ctx=takes_ctx)

    if func is not None:
        if not callable(func):
            raise TypeError("@tool must decorate a callable; did you mean @tool(...)?")
        return decorate(func)
    return decorate


def _analyze_signature(func: Callable[..., Any]) -> tuple[bool, frozenset[str]]:
    """Detect an injected context parameter and Annotated secret markers.

    Robust against PEP 563 (``from __future__ import annotations``): the raw
    annotation may be the *string* ``"ToolContext"``. We resolve hints when
    possible and fall back to string matching so ctx detection works in every
    module style.
    """
    signature = inspect.signature(func)
    parameters = list(signature.parameters.values())
    takes_ctx = False
    if parameters:
        first = parameters[0]
        if first.name in CONTEXT_PARAM_NAMES:
            from ghemud_agentkit.tools.base import ToolContext as _TC

            annotation = first.annotation
            if annotation is inspect.Signature.empty:
                takes_ctx = True  # named ctx/context with no annotation
            elif isinstance(annotation, type):
                takes_ctx = issubclass(annotation, _TC) or annotation is object
            else:
                # String annotation (PEP 563) — resolve if possible.
                resolved: Any = annotation
                try:
                    from typing import get_type_hints

                    hints = get_type_hints(func, include_extras=True)
                    resolved = hints.get(first.name, annotation)
                except Exception:
                    pass
                if isinstance(resolved, type):
                    takes_ctx = issubclass(resolved, _TC) or resolved is object
                else:
                    takes_ctx = "ToolContext" in str(annotation) or str(annotation) == "ctx"
    return takes_ctx, _collect_secret_fields(func)


class FunctionTool(Tool):
    """A :class:`ghemud_agentkit.tools.Tool` backed by a plain function.

    Async functions are awaited inline by :meth:`arun`. Sync functions run
    through :meth:`run`, which the runtime offloads to its bounded worker
    pool — a blocking tool can never stall the event loop by accident.
    """

    __slots__ = ("_ctx_param_name", "_func", "_takes_ctx")

    def __init__(
        self,
        func: Callable[..., Any],
        spec: ToolSpec,
        *,
        takes_ctx: bool = False,
    ) -> None:
        self._func = func
        self._takes_ctx = takes_ctx
        self._ctx_param_name: str | None = None
        if takes_ctx:
            first = next(iter(inspect.signature(func).parameters))
            self._ctx_param_name = first
        self.spec = spec
        try:
            functools.update_wrapper(self, func, updated=())  # type: ignore[arg-type]
        except (AttributeError, TypeError):  # pragma: no cover - exotic callables
            pass

    @property
    def func(self) -> Callable[..., Any]:
        """The wrapped function (useful for testing and direct calls)."""
        return self._func

    @property
    def takes_ctx(self) -> bool:
        return self._takes_ctx

    @property
    def is_async(self) -> bool:
        """True when the wrapped function is a coroutine *or async generator* function."""
        return inspect.iscoroutinefunction(self._func) or inspect.isasyncgenfunction(self._func)

    def _call_kwargs(self, ctx: ToolContext, kwargs: dict[str, Any]) -> dict[str, Any]:
        call_kwargs = dict(kwargs)
        if self._ctx_param_name is not None:
            call_kwargs[self._ctx_param_name] = ctx
        return call_kwargs

    def run(self, ctx: ToolContext, **kwargs: Any) -> Any:
        """Direct synchronous call — used when the runtime offloads to a thread."""
        if self.is_async:
            raise RuntimeError(
                f"tool {self.spec.name!r} wraps an async function; call arun() instead"
            )
        return self._func(**self._call_kwargs(ctx, kwargs))

    async def arun(self, ctx: ToolContext, **kwargs: Any) -> Any:
        if inspect.iscoroutinefunction(self._func):
            return await self._func(**self._call_kwargs(ctx, kwargs))
        if inspect.isasyncgenfunction(self._func):
            # Calling an async generator function returns the generator
            # synchronously; the runtime's streaming layer consumes it.
            return self._func(**self._call_kwargs(ctx, kwargs))
        # Sync function invoked via arun (direct call / tests): offload so we
        # never block the caller's event loop.
        return await asyncio.to_thread(self.run, ctx, **kwargs)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"FunctionTool({self.spec.name!r})"
