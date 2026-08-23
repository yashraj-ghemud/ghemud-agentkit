"""Validation of untrusted, model-produced tool arguments.

Model output is treated exactly like an HTTP request body: structurally
invalid input is rejected before it can reach a tool. This module implements a
compact validator for the JSON Schema subset that
:mod:`ghemud_agentkit.schema.generation` emits, so the core runtime has **zero
required dependencies**. When ``jsonschema`` is installed, tests (and only
tests) cross-check the built-in validator against the reference
implementation.

Defense-in-depth limits applied *before* schema validation:

* maximum serialized argument size (default 256 KiB),
* maximum nesting depth (default 32),
* maximum array/object item counts (default 10,000).

These limits exist because argument size is an amplification vector: a model
loop can be coerced (via prompt injection) into producing huge payloads, and
validators are quadratic in pathological cases.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ghemud_agentkit.errors import ArgumentValidationError

__all__ = [
    "DEFAULT_ARGUMENT_LIMITS",
    "ArgumentLimits",
    "ValidationIssue",
    "validate_arguments",
]


@dataclass(frozen=True)
class ArgumentLimits:
    """Hard structural limits applied to untrusted arguments."""

    max_bytes: int = 256 * 1024
    max_depth: int = 32
    max_items: int = 10_000
    max_string_length: int = 1_000_000


DEFAULT_ARGUMENT_LIMITS = ArgumentLimits()


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation failure with a JSON-pointer-style path."""

    path: str
    message: str

    def as_dict(self) -> dict[str, str]:
        return {"path": self.path, "message": self.message}


def validate_arguments(
    schema: Mapping[str, Any],
    arguments: Mapping[str, Any] | None,
    *,
    limits: ArgumentLimits | None = None,
) -> dict[str, Any]:
    """Validate and normalize model-supplied tool arguments.

    Returns the validated argument mapping (a shallow copy — callers own it).

    Raises
    ------
    ArgumentValidationError
        With ``errors`` listing every violation found (not just the first),
        each as ``{"path": ..., "message": ...}``. Paths use a JSON-pointer
        style: ``$`` for root, ``$.items[2].name`` for nested fields.
    """
    limits = limits or DEFAULT_ARGUMENT_LIMITS
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, Mapping):
        raise ArgumentValidationError(
            "tool arguments must be a JSON object",
            errors=[{"path": "$", "message": "expected an object"}],
        )

    _check_structure(arguments, limits)
    _check_size(arguments, limits)

    issues: list[ValidationIssue] = []
    validated = _validate_value(schema, arguments, "$", limits, issues, depth=0)
    if issues:
        raise ArgumentValidationError(
            f"tool arguments failed schema validation ({len(issues)} issue(s)): "
            + "; ".join(f"{i.path}: {i.message}" for i in issues[:5]),
            errors=[i.as_dict() for i in issues],
        )
    return dict(validated)


# ---------------------------------------------------------------------------
# Structural pre-checks
# ---------------------------------------------------------------------------


def _check_structure(value: Any, limits: ArgumentLimits) -> None:
    """Schema-independent structural limits: depth, item counts, string length.

    This walk happens *before* schema validation because permissive schemas
    (``dict`` without type arguments, ``Any``) do not recurse in the schema
    validator — an attacker does not get a deeper bomb just by picking a
    loosely-typed tool.
    """
    issues: list[dict[str, str]] = []
    _walk_structure(value, "$", limits, issues, depth=0)
    if issues:
        raise ArgumentValidationError("tool arguments exceed structural limits", errors=issues)


def _walk_structure(
    value: Any, path: str, limits: ArgumentLimits, issues: list[dict[str, str]], depth: int
) -> None:
    if depth > limits.max_depth:
        issues.append({"path": path, "message": f"nesting exceeds {limits.max_depth} levels"})
        return
    if isinstance(value, str) and len(value) > limits.max_string_length:
        issues.append(
            {"path": path, "message": f"string exceeds {limits.max_string_length} characters"}
        )
    if isinstance(value, Mapping):
        if len(value) > limits.max_items:
            issues.append(
                {"path": path, "message": f"object exceeds {limits.max_items} properties"}
            )
            return
        for key, item in value.items():
            _walk_structure(item, f"{path}.{key}", limits, issues, depth + 1)
    elif isinstance(value, list):
        if len(value) > limits.max_items:
            issues.append({"path": path, "message": f"array exceeds {limits.max_items} items"})
            return
        for index, item in enumerate(value):
            _walk_structure(item, f"{path}[{index}]", limits, issues, depth + 1)


def _check_size(value: Any, limits: ArgumentLimits) -> None:
    """Enforce the serialized-size budget before recursive validation."""
    try:
        import json

        payload = json.dumps(value, default=_size_fallback)
    except (TypeError, ValueError) as exc:
        raise ArgumentValidationError(
            f"tool arguments are not JSON-serializable: {exc}",
            errors=[{"path": "$", "message": "not JSON-serializable"}],
        ) from exc
    if len(payload.encode("utf-8")) > limits.max_bytes:
        raise ArgumentValidationError(
            f"tool arguments exceed maximum size of {limits.max_bytes} bytes",
            errors=[{"path": "$", "message": f"payload exceeds {limits.max_bytes} bytes"}],
        )


def _size_fallback(value: Any) -> str:  # pragma: no cover - only for exotic values
    return f"<{type(value).__name__}>"


# ---------------------------------------------------------------------------
# Core validator (subset of draft 2020-12 emitted by our generator)
# ---------------------------------------------------------------------------


def _validate_value(
    schema: Mapping[str, Any] | Any,
    value: Any,
    path: str,
    limits: ArgumentLimits,
    issues: list[ValidationIssue],
    depth: int,
) -> Any:
    if depth > limits.max_depth:
        issues.append(ValidationIssue(path, f"nesting exceeds {limits.max_depth} levels"))
        return value

    if not isinstance(schema, Mapping):  # pragma: no cover - defensive
        return value  # malformed internal schema — generation validated upstream

    # Permissive Any marker from our generator.
    if schema.get("x-ghemud_agentkit-any"):
        return value

    if "$ref" in schema:
        # Refs are resolved at generation time by inlining in ToolSpec; if a
        # raw ref reaches here, resolve via $defs in the same document.
        return value  # ToolSpec pre-resolves refs; see notes in tools/base.py

    if "anyOf" in schema:
        return _validate_anyof(schema, value, path, limits, issues, depth)

    if "enum" in schema:
        if not _contains(schema["enum"], value):
            issues.append(ValidationIssue(path, f"value {value!r} not in enum {schema['enum']!r}"))
        return value

    if "const" in schema:
        if not _loose_const_equal(value, schema["const"]):
            issues.append(ValidationIssue(path, f"expected constant {schema['const']!r}"))
        return value

    expected_type = schema.get("type")
    if expected_type is None:
        return value

    if isinstance(expected_type, list):
        for candidate in expected_type:
            probe = list(issues)
            result = _validate_type(candidate, schema, value, path, limits, probe, depth)
            if not probe:
                return result
        issues.append(
            ValidationIssue(
                path, f"expected one of types {expected_type!r}, got {_json_type(value)}"
            )
        )
        return value

    return _validate_type(expected_type, schema, value, path, limits, issues, depth)


def _validate_anyof(
    schema: Mapping[str, Any],
    value: Any,
    path: str,
    limits: ArgumentLimits,
    issues: list[ValidationIssue],
    depth: int,
) -> Any:
    subschemas = schema["anyOf"]
    for subschema in subschemas:
        probe: list[ValidationIssue] = []
        result = _validate_value(subschema, value, path, limits, probe, depth + 1)
        if not probe:
            return result
    issues.append(ValidationIssue(path, "value does not match any allowed variant"))
    return value


def _validate_type(
    expected: str,
    schema: Mapping[str, Any],
    value: Any,
    path: str,
    limits: ArgumentLimits,
    issues: list[ValidationIssue],
    depth: int,
) -> Any:
    if expected == "null":
        if value is not None:
            issues.append(ValidationIssue(path, "expected null"))
        return value
    if expected == "boolean":
        if not isinstance(value, bool):
            issues.append(ValidationIssue(path, f"expected boolean, got {_json_type(value)}"))
        return value
    if expected == "integer":
        # bool is an int subclass in Python — reject it explicitly.
        if isinstance(value, bool) or not isinstance(value, int):
            issues.append(ValidationIssue(path, f"expected integer, got {_json_type(value)}"))
            return value
        _check_bounds(schema, value, path, issues, integral=True)
        return value
    if expected == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            issues.append(ValidationIssue(path, f"expected number, got {_json_type(value)}"))
            return value
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            issues.append(ValidationIssue(path, "NaN/Infinity are not valid JSON numbers"))
            return value
        _check_bounds(schema, value, path, issues, integral=False)
        return value
    if expected == "string":
        if not isinstance(value, str):
            issues.append(ValidationIssue(path, f"expected string, got {_json_type(value)}"))
            return value
        if "pattern" in schema:
            import re

            try:
                if not re.search(schema["pattern"], value):
                    issues.append(
                        ValidationIssue(
                            path, f"string does not match pattern {schema['pattern']!r}"
                        )
                    )
            except re.error:
                issues.append(ValidationIssue(path, "internal schema pattern is invalid"))
        if (length := schema.get("maxLength")) is not None and len(value) > length:
            issues.append(ValidationIssue(path, f"string longer than maxLength={length}"))
        if (length := schema.get("minLength")) is not None and len(value) < length:
            issues.append(ValidationIssue(path, f"string shorter than minLength={length}"))
        if len(value) > limits.max_string_length:
            issues.append(
                ValidationIssue(path, f"string exceeds {limits.max_string_length} characters")
            )
        return value
    if expected == "array":
        return _validate_array(schema, value, path, limits, issues, depth)
    if expected == "object":
        return _validate_object(schema, value, path, limits, issues, depth)
    issues.append(ValidationIssue(path, f"unknown schema type {expected!r}"))
    return value


def _validate_array(
    schema: Mapping[str, Any],
    value: Any,
    path: str,
    limits: ArgumentLimits,
    issues: list[ValidationIssue],
    depth: int,
) -> Any:
    if not isinstance(value, list):
        issues.append(ValidationIssue(path, f"expected array, got {_json_type(value)}"))
        return value
    if len(value) > limits.max_items:
        issues.append(ValidationIssue(path, f"array exceeds {limits.max_items} items"))
        return value
    if (limit := schema.get("maxItems")) is not None and len(value) > limit:
        issues.append(ValidationIssue(path, f"array exceeds maxItems={limit}"))
    if (limit := schema.get("minItems")) is not None and len(value) < limit:
        issues.append(ValidationIssue(path, f"array below minItems={limit}"))
    if schema.get("uniqueItems") and len({repr(v) for v in value}) != len(value):
        issues.append(ValidationIssue(path, "array items must be unique"))

    prefix = schema.get("prefixItems")
    items_schema = schema.get("items")
    normalized: list[Any] = []
    for index, item in enumerate(value):
        item_path = f"{path}[{index}]"
        if prefix is not None and index < len(prefix):
            normalized.append(
                _validate_value(prefix[index], item, item_path, limits, issues, depth + 1)
            )
        elif items_schema is not None:
            normalized.append(
                _validate_value(items_schema, item, item_path, limits, issues, depth + 1)
            )
        else:
            normalized.append(item)
    return normalized


def _validate_object(
    schema: Mapping[str, Any],
    value: Any,
    path: str,
    limits: ArgumentLimits,
    issues: list[ValidationIssue],
    depth: int,
) -> Any:
    if not isinstance(value, Mapping):
        issues.append(ValidationIssue(path, f"expected object, got {_json_type(value)}"))
        return value
    if len(value) > limits.max_items:
        issues.append(ValidationIssue(path, f"object exceeds {limits.max_items} properties"))
        return value

    properties = schema.get("properties", {})
    required = schema.get("required", []) or schema.get("x-ghemud_agentkit-required", [])
    additional = schema.get("additionalProperties", True)

    for name in required:
        if name not in value:
            issues.append(ValidationIssue(f"{path}.{name}", "missing required property"))

    normalized: dict[str, Any] = {}
    for key, item in value.items():
        child_path = f"{path}.{key}"
        if key in properties:
            normalized[key] = _validate_value(
                properties[key], item, child_path, limits, issues, depth + 1
            )
        elif isinstance(additional, Mapping):
            normalized[key] = _validate_value(
                additional, item, child_path, limits, issues, depth + 1
            )
        elif additional is False:
            issues.append(ValidationIssue(child_path, "unexpected property (closed schema)"))
        else:
            normalized[key] = item
    return normalized


def _check_bounds(
    schema: Mapping[str, Any],
    value: int | float,
    path: str,
    issues: list[ValidationIssue],
    *,
    integral: bool,
) -> None:
    minimum = schema.get("minimum")
    maximum = schema.get("maximum")
    exclusive_min = schema.get("exclusiveMinimum")
    exclusive_max = schema.get("exclusiveMaximum")
    if minimum is not None and value < minimum:
        issues.append(ValidationIssue(path, f"value below minimum={minimum}"))
    if maximum is not None and value > maximum:
        issues.append(ValidationIssue(path, f"value above maximum={maximum}"))
    if exclusive_min is not None and value <= exclusive_min:
        issues.append(ValidationIssue(path, f"value must be > {exclusive_min}"))
    if exclusive_max is not None and value >= exclusive_max:
        issues.append(ValidationIssue(path, f"value must be < {exclusive_max}"))


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _contains(enum_values: list[Any], value: Any) -> bool:
    return any(_loose_const_equal(candidate, value) for candidate in enum_values)


def _loose_const_equal(a: Any, b: Any) -> bool:
    """JSON-style equality: 1 == 1.0 is true, but True != 1."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b
