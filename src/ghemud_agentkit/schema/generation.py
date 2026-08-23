"""Deterministic JSON Schema generation from Python type hints.

The generator powers two guarantees:

1. **Discovery consistency** — the schema a model sees when discovering tools
   is byte-for-byte the schema the runtime validates arguments against.
2. **Fail-closed typing** — annotations the generator cannot faithfully
   represent raise :class:`UnsupportedTypingError` instead of degrading to a
   permissive ``{}`` schema. A permissive schema silently disables validation,
   which is a security regression, never a convenience.

Supported constructs
--------------------
========================  =============================================
Python                    JSON Schema (draft 2020-12)
========================  =============================================
``bool``                  ``{"type": "boolean"}``
``int``                   ``{"type": "integer"}``
``float``                 ``{"type": "number"}``
``str``                   ``{"type": "string"}``
``Literal["a", 1]``       ``{"enum": [...]}`` / ``{"const": ...}``
``enum.Enum`` subclasses   ``{"enum": [...]}`` with python-to-json values
``list[T]`` / ``set[T]``  ``{"type": "array", "items": T}``
``tuple[T, U]``           fixed-length array with ``prefixItems``
``dict[str, V]``          ``{"type": "object", "additionalProperties": V}``
``X | None``              ``anyOf`` with ``null`` (or shortcut form)
``datetime`` / ``date``   ``{"type": "string", "format": "date-time"|"date"}``
``uuid.UUID``             ``{"type": "string", "format": "uuid"}``
``pathlib.Path``          ``{"type": "string", "format": "path"}``
dataclasses               object with typed properties
Pydantic v2 models*       object (schema delegated to pydantic, sanitized)
``Any``                   ``{}`` **with ``"x-ghemud_agentkit-any": true`` marker**
========================  =============================================

(*) only when pydantic is installed; it is an optional dependency.

Determinism: object property order follows declaration order (stable in
Python), ``$defs`` names are derived from class names, and the generator never
incorporates memory addresses or timestamps, so ``generate_schema`` output is
stable across processes and runs.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import datetime
import enum
import inspect
import sys
import types
import typing
import uuid
from collections.abc import Callable, Mapping
from pathlib import PurePath
from typing import Any, Union, get_args, get_origin, get_type_hints

from ghemud_agentkit.errors import SchemaGenerationError, UnsupportedTypingError

__all__ = [
    "SCHEMA_DIALECT",
    "SCHEMA_GENERATOR_VERSION",
    "canonical_schema_json",
    "generate_schema",
    "schema_for_callable",
]

#: JSON Schema dialect emitted by this generator version.
SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"

#: Bumped whenever the mapping rules change in a way that alters output.
SCHEMA_GENERATOR_VERSION = 1

_MAX_RECURSION_DEPTH = 12


def canonical_schema_json(schema: Mapping[str, Any]) -> str:
    """Serialize a schema deterministically (sorted keys, compact separators).

    Deterministic serialization is what allows schema digests to be compared
    across processes — used by the audit trail and the MCP adapter to prove
    that the schema exposed externally matches the one validated internally.
    """
    return _stable_json(schema)


def _stable_json(value: Any) -> str:
    if isinstance(value, collections.abc.Mapping):
        return (
            "{"
            + ",".join(
                f"{_stable_json(str(k))}:{_stable_json(v)}" for k, v in sorted(value.items())
            )
            + "}"
        )
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_stable_json(v) for v in value) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, enum.Enum):
        return _stable_json(_enum_value(value))
    return _stable_json(str(value)) if not isinstance(value, str) else _stable_json_str(value)


def _stable_json_str(s: str) -> str:
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _enum_value(member: enum.Enum) -> Any:
    value = member.value
    if isinstance(value, (str, int, float, bool)):
        return value
    raise UnsupportedTypingError(
        f"enum {type(member).__name__} has non-JSON value {value!r}; "
        "use str/int/float/bool enum values"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_schema(annotation: Any) -> dict[str, Any]:
    """Generate a JSON Schema fragment for a single type annotation.

    Raises :class:`UnsupportedTypingError` for constructs that cannot be
    represented faithfully (see module docstring for the fail-closed policy).
    """
    defs: dict[str, dict[str, Any]] = {}
    schema = _schema_for(annotation, defs, depth=0)
    if defs:
        schema = {**schema, "$defs": defs}
    return schema


def schema_for_callable(
    func: Callable[..., Any],
    *,
    skip_first: bool = False,
) -> dict[str, Any]:
    """Build the ``{"type": "object", ...}`` schema for a callable's parameters.

    Parameters
    ----------
    func:
        The function whose signature is inspected.
    skip_first:
        Drop the first positional parameter. Used by the ``@tool`` decorator
        when a tool declares an injected ``ctx: ToolContext`` parameter that
        is supplied by the runtime and must never be model-visible.

    Notes
    -----
    ``*args``/``**kwargs`` raise :class:`UnsupportedTypingError`: variadic
    parameters cannot be schema-described, and models would be shown an
    infinitely permissive surface. Positional-only parameters are likewise
    rejected — tools should accept keyword arguments so model output maps
    cleanly onto the call.
    """
    signature = inspect.signature(func)
    try:
        hints = get_type_hints(func, include_extras=True)
    except Exception:
        # A bogus/unresolvable RETURN annotation must not sink parameter
        # schemas — resolve parameters individually and let per-parameter
        # failures surface with precise messages.
        hints = {}
        for param_name, param in signature.parameters.items():
            annotation = param.annotation
            if isinstance(annotation, str):
                try:
                    hints[param_name] = eval(annotation, getattr(func, "__globals__", {}))
                except Exception:
                    pass  # reported below as a missing annotation

    properties: dict[str, dict[str, Any]] = {}
    required: list[str] = []
    defs: dict[str, dict[str, Any]] = {}

    for index, (name, param) in enumerate(signature.parameters.items()):
        if skip_first and index == 0:
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise UnsupportedTypingError(
                f"tool {getattr(func, '__name__', func)!r} has variadic parameter "
                f"{name!r}; tools must declare explicit keyword parameters"
            )
        if param.kind is param.POSITIONAL_ONLY:
            raise UnsupportedTypingError(
                f"tool parameter {name!r} is positional-only; use normal parameters "
                "so model-supplied kwargs can be bound safely"
            )
        annotation = hints.get(name, param.annotation)
        if annotation is inspect.Parameter.empty or annotation is ParameterEmpty:
            raise UnsupportedTypingError(
                f"parameter {name!r} of {getattr(func, '__name__', func)!r} has no type "
                "annotation; Ghemud AgentKit requires annotations so arguments can be validated"
            )
        prop_schema = _schema_for(annotation, defs, depth=0)
        if param.default is not inspect.Parameter.empty and param.default is not ParameterEmpty:
            if param.default is not None:
                prop_schema.setdefault("default", _jsonable(param.default))
        else:
            required.append(name)
        properties[name] = prop_schema

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
        "x-ghemud_agentkit-required": sorted(required),
    }
    if required:
        schema["required"] = required
    if defs:
        schema["$defs"] = defs
    return schema


class _Empty:
    """Sentinel distinguishable from ``inspect.Parameter.empty`` in edge cases."""


ParameterEmpty = _Empty


# ---------------------------------------------------------------------------
# Type-mapping engine
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """Convert a Python default/enum value to a JSON-compatible one."""
    if isinstance(value, enum.Enum):
        return _jsonable(_enum_value(value))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, set):  # unordered -> sorted for determinism
        return sorted(_jsonable(v) for v in value)
    if isinstance(value, frozenset):
        return sorted(_jsonable(v) for v in value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    raise UnsupportedTypingError(
        f"default value {value!r} is not JSON-compatible; provide a JSON-compatible default"
    )


def _schema_for(annotation: Any, defs: dict[str, dict[str, Any]], depth: int) -> dict[str, Any]:
    if depth > _MAX_RECURSION_DEPTH:
        raise UnsupportedTypingError(
            "type nesting exceeds maximum schema depth "
            f"({_MAX_RECURSION_DEPTH}); flatten the annotation"
        )

    # Unwrap Annotated[...] — metadata may carry ghemud_agentkit markers.
    origin = get_origin(annotation)
    if hasattr(annotation, "__metadata__"):  # Annotated[X, *meta] on all Pythons
        args = get_args(annotation)
        if args:
            base, *metadata = args
            schema = _schema_for(base, defs, depth + 1)
            for meta in metadata:
                schema = _apply_metadata(schema, meta)
            return schema

    # `Any` — explicit permissive escape hatch, marked so audits can find it.
    if annotation is Any:
        return {"x-ghemud_agentkit-any": True}

    if annotation is type(None):
        return {"type": "null"}

    # Primitives
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is str:
        return {"type": "string"}
    if annotation is bytes:
        # Model-supplied bytes arrive as base64 strings; the runtime decodes.
        return {"type": "string", "contentEncoding": "base64"}

    # Dates / times / uuid
    if annotation is datetime.datetime:
        return {"type": "string", "format": "date-time"}
    if annotation is datetime.date:
        return {"type": "string", "format": "date"}
    if annotation is datetime.time:
        return {"type": "string", "format": "time"}
    if annotation is datetime.timedelta:
        return {"type": "number", "x-ghemud_agentkit-unit": "seconds"}
    if annotation is uuid.UUID:
        return {"type": "string", "format": "uuid"}
    if isinstance(annotation, type) and issubclass(annotation, PurePath):
        return {"type": "string", "format": "path"}

    # Literals
    if origin is typing.Literal:
        values = [_jsonable(v) for v in get_args(annotation)]
        return {"enum": values} if len(values) > 1 else {"const": values[0]}

    # Enums
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        values = [_jsonable(member.value) for member in annotation]
        return {"enum": values, "x-ghemud_agentkit-enum": annotation.__name__}

    # Unions (X | None, X | Y)
    if origin is Union or (sys.version_info >= (3, 10) and isinstance(annotation, types.UnionType)):
        args = get_args(annotation)
        non_none = [a for a in args if a is not type(None)]
        has_none = len(non_none) < len(args)
        subschemas = [_schema_for(a, defs, depth + 1) for a in non_none]
        if has_none:
            subschemas = [*subschemas, {"type": "null"}]
        if len(subschemas) == 1:
            return subschemas[0]
        # `X | None` is by far the common case: emit compact anyOf.
        return {"anyOf": subschemas}

    # Sequences
    if origin in (list, collections.abc.Sequence):
        args = get_args(annotation)
        items = _schema_for(args[0], defs, depth + 1) if args else {}
        return {"type": "array", "items": items}
    if origin in (set, frozenset):
        args = get_args(annotation)
        items = _schema_for(args[0], defs, depth + 1) if args else {}
        return {"type": "array", "items": items, "uniqueItems": True}

    # Tuples: fixed arity -> prefixItems; variadic -> items + prefixItems
    if origin is tuple:
        args = get_args(annotation)
        if not args:
            return {"type": "array"}
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": _schema_for(args[0], defs, depth + 1)}
        prefix: list[dict[str, Any]] = [_schema_for(a, defs, depth + 1) for a in args]
        return {
            "type": "array",
            "prefixItems": prefix,
            "minItems": len(prefix),
            "maxItems": len(prefix),
        }

    # Mappings
    if origin in (dict, collections.abc.Mapping) or (
        isinstance(annotation, type)
        and issubclass(annotation, dict)
        and not get_args(annotation)
        and annotation is not dict
    ):
        args = get_args(annotation)
        if args and args[0] is not str:
            raise UnsupportedTypingError(
                f"mapping keys must be str for JSON Schema, got {args[0]!r}"
            )
        value_schema = _schema_for(args[1], defs, depth + 1) if args and len(args) > 1 else {}
        return {"type": "object", "additionalProperties": value_schema}
    if isinstance(annotation, type) and issubclass(annotation, dict):
        return {"type": "object"}

    # Dataclasses
    if dataclasses.is_dataclass(annotation) and isinstance(annotation, type):
        return _schema_for_dataclass(annotation, defs, depth)

    # Pydantic (optional)
    pydantic_schema = _try_pydantic(annotation, defs)
    if pydantic_schema is not None:
        return pydantic_schema

    raise UnsupportedTypingError(
        f"unsupported type annotation {annotation!r}: Ghemud AgentKit refuses to emit a "
        "permissive schema for types it cannot represent. Use primitives, "
        "Literal/Enum, list/dict/tuple, dataclasses, pydantic models, or Any."
    )


def _apply_metadata(schema: dict[str, Any], meta: Any) -> dict[str, Any]:
    """Apply ``Annotated[..., meta]`` markers to a schema."""
    if isinstance(meta, collections.abc.Mapping):
        for key, value in meta.items():
            if key.startswith("x-") or key in _ALLOWED_META_KEYS:
                schema[key] = _jsonable(value)
        return schema
    if isinstance(meta, str):
        # Annotated[str, "user display name"] -> description
        schema["description"] = meta
        return schema
    if dataclasses.is_dataclass(meta) and hasattr(meta, "__ghemud_agentkit_marker__"):
        for field in dataclasses.fields(meta):
            schema[field.name] = _jsonable(getattr(meta, field.name))
        return schema
    return schema


_ALLOWED_META_KEYS: frozenset[str] = frozenset(
    {
        "description",
        "title",
        "default",
        "examples",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "format",
        "secret",
    }
)


def _schema_for_dataclass(cls: type, defs: dict[str, dict[str, Any]], depth: int) -> dict[str, Any]:
    try:
        hints = get_type_hints(cls, include_extras=True)
    except Exception as exc:
        raise SchemaGenerationError(
            f"cannot resolve hints for dataclass {cls.__name__}: {exc}"
        ) from exc

    properties: dict[str, dict[str, Any]] = {}
    required: list[str] = []
    for field in dataclasses.fields(cls):
        prop = _schema_for(hints.get(field.name, field.type), defs, depth + 1)
        if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING:
            required.append(field.name)
        elif field.default is not dataclasses.MISSING:
            try:
                prop.setdefault("default", _jsonable(field.default))
            except UnsupportedTypingError:
                pass  # non-JSON default: omit rather than fail, validation still applies
        properties[field.name] = prop

    ref_name = _defs_name(cls, defs)
    defs[ref_name] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
        "x-ghemud_agentkit-required": sorted(required),
        **({"required": required} if required else {}),
    }
    return {"$ref": f"#/$defs/{ref_name}"}


def _defs_name(cls: type, defs: dict[str, dict[str, Any]]) -> str:
    """Deduplicate $defs names when different classes share a name."""
    base = cls.__name__
    name, counter = base, 2
    while name in defs and defs[name].get("x-ghemud_agentkit-class") != qualname(cls):
        name = f"{base}{counter}"
        counter += 1
    return name


def qualname(cls: type) -> str:
    return getattr(cls, "__qualname__", cls.__name__)


def _try_pydantic(annotation: Any, defs: dict[str, Any]) -> dict[str, Any] | None:
    """Delegate schema generation to pydantic when the annotation is a model.

    Provider-specific types never leak: only the plain-dict JSON Schema is
    returned, with model definitions folded into ``$defs`` to keep the output
    shape identical to the built-in generator.
    """
    model_types = _pydantic_model_types()
    if model_types is None:
        return None
    if not isinstance(annotation, type) or not issubclass(annotation, model_types):
        return None
    schema_factory = getattr(annotation, "model_json_schema", None)
    if not callable(schema_factory):
        return None
    try:
        raw = schema_factory(ref_template="#/$defs/{model}")
    except Exception as exc:
        raise SchemaGenerationError(
            f"pydantic failed to generate schema for {annotation.__name__}: {exc}"
        ) from exc

    folded = _fold_pydantic_defs(raw, defs)
    # Mark provenance so audits can distinguish delegated schemas.
    folded["x-ghemud_agentkit-source"] = "pydantic"
    return folded


def _fold_pydantic_defs(raw: dict[str, Any], defs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    nested = raw.pop("$defs", {})
    result = dict(raw)
    for name, sub in nested.items():
        target = name
        counter = 2
        while target in defs and defs[target] != sub:
            target = f"{name}{counter}"
            counter += 1
        defs[target] = sub
    return result


_UNSET: object = object()
_PYDANTIC_MODEL_TYPES: tuple[type, ...] | object | None = _UNSET


def _pydantic_model_types() -> tuple[type, ...] | None:
    """Return a ``(BaseModel,)`` tuple, or ``None`` when pydantic is absent.

    The import is attempted lazily exactly once and cached: pydantic is an
    optional dependency, and importing it eagerly from the schema module would
    make the core runtime depend on an extra that many deployments never use.
    """
    global _PYDANTIC_MODEL_TYPES
    if _PYDANTIC_MODEL_TYPES is _UNSET:
        try:  # pragma: no cover - environment-dependent branch
            from pydantic import BaseModel

            _PYDANTIC_MODEL_TYPES = (BaseModel,)
        except ImportError:  # pragma: no cover - environment-dependent branch
            _PYDANTIC_MODEL_TYPES = None
    assert _PYDANTIC_MODEL_TYPES is None or isinstance(_PYDANTIC_MODEL_TYPES, tuple)
    types: tuple[type, ...] | None = _PYDANTIC_MODEL_TYPES
    return types
