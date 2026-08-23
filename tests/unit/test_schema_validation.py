"""Argument validation tests — the untrusted-input boundary."""

from __future__ import annotations

from typing import Annotated, Literal

import pytest

from ghemud_agentkit.errors import ArgumentValidationError
from ghemud_agentkit.schema.generation import schema_for_callable
from ghemud_agentkit.schema.validation import (
    ArgumentLimits,
    validate_arguments,
)


def _schema(fn) -> dict:
    return schema_for_callable(fn)


def typed_fn(
    a: int,
    b: str = "x",
    tags: list[str] | None = None,
    mode: Literal["fast", "slow"] = "fast",
    limit: int = 10,
) -> str:  # pragma: no cover - schema target only
    return b


SCHEMA = _schema(typed_fn)


def test_valid_arguments_pass_and_copy_returned() -> None:
    validated = validate_arguments(SCHEMA, {"a": 1})
    assert validated["a"] == 1
    # defaults are NOT injected — the tool callable's own defaults apply
    assert "b" not in validated


def test_missing_required_property() -> None:
    with pytest.raises(ArgumentValidationError) as excinfo:
        validate_arguments(SCHEMA, {})
    assert any(e["path"] == "$.a" and "missing" in e["message"] for e in excinfo.value.errors)


def test_wrong_type_rejected() -> None:
    with pytest.raises(ArgumentValidationError) as excinfo:
        validate_arguments(SCHEMA, {"a": "one"})
    assert excinfo.value.errors[0]["path"] == "$.a"


def test_bool_is_not_integer() -> None:
    with pytest.raises(ArgumentValidationError):
        validate_arguments(SCHEMA, {"a": True})


def test_float_not_accepted_for_integer() -> None:
    with pytest.raises(ArgumentValidationError):
        validate_arguments(SCHEMA, {"a": 1.5})


def test_unknown_property_rejected_closed_schema() -> None:
    with pytest.raises(ArgumentValidationError) as excinfo:
        validate_arguments(SCHEMA, {"a": 1, "surprise": True})
    assert any("unexpected property" in e["message"] for e in excinfo.value.errors)


def test_enum_literal_enforced() -> None:
    with pytest.raises(ArgumentValidationError):
        validate_arguments(SCHEMA, {"a": 1, "mode": "ludicrous"})


def test_null_only_where_optional() -> None:
    def fn(s: str | None = None) -> str:  # pragma: no cover - schema target
        return s or ""

    schema = _schema(fn)
    assert validate_arguments(schema, {"s": None}) == {"s": None}
    assert validate_arguments(schema, {"s": "ok"}) == {"s": "ok"}
    with pytest.raises(ArgumentValidationError):
        validate_arguments(schema, {"s": 5})


def test_non_object_arguments_rejected() -> None:
    with pytest.raises(ArgumentValidationError):
        validate_arguments(SCHEMA, [1, 2, 3])


def test_none_arguments_treated_as_empty() -> None:
    def all_optional(a: int = 1) -> int:  # pragma: no cover - schema target
        return a

    assert validate_arguments(_schema(all_optional), None) == {}


def test_all_errors_reported_not_just_first() -> None:
    with pytest.raises(ArgumentValidationError) as excinfo:
        validate_arguments(SCHEMA, {"a": "bad", "mode": "nope", "extra": 1})
    paths = {e["path"] for e in excinfo.value.errors}
    assert "$.a" in paths and "$.mode" in paths and "$.extra" in paths


def test_nested_error_paths() -> None:
    def nested(items: list[dict[str, int]]) -> str:  # pragma: no cover
        return "x"

    schema = _schema(nested)
    with pytest.raises(ArgumentValidationError) as excinfo:
        validate_arguments(schema, {"items": [{"n": 1}, {"n": "two"}]})
    assert any(e["path"] == "$.items[1].n" for e in excinfo.value.errors)


def test_oversized_payload_rejected_before_validation() -> None:
    limits = ArgumentLimits(max_bytes=256)
    big = "x" * 1024

    def big_fn(text: str) -> str:  # pragma: no cover
        return text

    with pytest.raises(ArgumentValidationError, match="maximum size"):
        validate_arguments(_schema(big_fn), {"text": big}, limits=limits)


def test_deeply_nested_payload_rejected() -> None:
    limits = ArgumentLimits(max_depth=4)
    payload: dict = {}
    node = payload
    for _ in range(10):
        node["child"] = {}
        node = node["child"]

    def dict_fn(data: dict) -> dict:  # pragma: no cover
        return data

    with pytest.raises(ArgumentValidationError) as excinfo:
        validate_arguments(_schema(dict_fn), {"data": payload}, limits=limits)
    assert any("nesting" in e["message"] for e in excinfo.value.errors)


def test_huge_array_rejected() -> None:
    limits = ArgumentLimits(max_items=100)

    def list_fn(items: list[int]) -> int:  # pragma: no cover
        return len(items)

    with pytest.raises(ArgumentValidationError):
        validate_arguments(_schema(list_fn), {"items": list(range(500))}, limits=limits)


def test_nan_and_infinity_rejected() -> None:
    def num_fn(x: float) -> float:  # pragma: no cover
        return x

    schema = _schema(num_fn)
    with pytest.raises(ArgumentValidationError):
        validate_arguments(schema, {"x": float("nan")})
    with pytest.raises(ArgumentValidationError):
        validate_arguments(schema, {"x": float("inf")})


def test_numeric_bounds_from_annotated() -> None:
    def bounded(q: Annotated[int, {"minimum": 1, "maximum": 10}]) -> int:  # pragma: no cover
        return q

    schema = _schema(bounded)
    validate_arguments(schema, {"q": 5})
    with pytest.raises(ArgumentValidationError):
        validate_arguments(schema, {"q": 0})
    with pytest.raises(ArgumentValidationError):
        validate_arguments(schema, {"q": 11})


def test_cross_check_against_jsonschema_reference() -> None:
    """When jsonschema is installed, verify parity with the reference impl."""
    jsonschema = pytest.importorskip("jsonschema")

    cases = [
        (SCHEMA, {"a": 1}, True),
        (SCHEMA, {"a": "x"}, False),
        (SCHEMA, {"a": 1, "extra": 2}, False),
    ]

    # nested-object parity through typed parameters
    def with_list(items: list[int]) -> int:  # pragma: no cover - schema target
        return len(items)

    list_schema = _schema(with_list)
    cases += [
        (list_schema, {"items": [1, 2]}, True),
        (list_schema, {"items": ["1"]}, False),
        (list_schema, {"items": [1, True]}, False),
    ]
    validator_cls = jsonschema.Draft202012Validator
    for schema, payload, should_pass in cases:
        our_result = True
        try:
            validate_arguments(schema, payload)
        except ArgumentValidationError:
            our_result = False
        ref_result = validator_cls(dict(schema)).is_valid(payload)
        assert our_result == should_pass, (schema, payload)
        assert ref_result == should_pass, (schema, payload)
