"""Schema generation tests — determinism, coverage, fail-closed typing."""

from __future__ import annotations

import dataclasses
import enum
import uuid
from datetime import date, datetime
from typing import Annotated, Any, Literal

import pytest

from ghemud_agentkit.errors import UnsupportedTypingError
from ghemud_agentkit.schema.generation import (
    SCHEMA_GENERATOR_VERSION,
    canonical_schema_json,
    generate_schema,
    schema_for_callable,
)


class Color(enum.Enum):
    RED = "red"
    GREEN = "green"


@dataclasses.dataclass
class Address:
    street: str
    city: str
    zip_code: str = "00000"


@dataclasses.dataclass
class Person:
    name: str
    age: int
    address: Address
    tags: list[str] = dataclasses.field(default_factory=list)


def test_primitive_types() -> None:
    assert generate_schema(int) == {"type": "integer"}
    assert generate_schema(float) == {"type": "number"}
    assert generate_schema(str) == {"type": "string"}
    assert generate_schema(bool) == {"type": "boolean"}


def test_temporal_and_uuid_types() -> None:
    assert generate_schema(datetime) == {"type": "string", "format": "date-time"}
    assert generate_schema(date) == {"type": "string", "format": "date"}
    assert generate_schema(uuid.UUID) == {"type": "string", "format": "uuid"}


def test_literal_and_enum() -> None:
    assert generate_schema(Literal["a"]) == {"const": "a"}
    assert generate_schema(Literal["a", "b"]) == {"enum": ["a", "b"]}
    schema = generate_schema(Color)
    assert schema["enum"] == ["red", "green"]
    assert schema["x-ghemud_agentkit-enum"] == "Color"


def test_containers() -> None:
    assert generate_schema(list[int]) == {"type": "array", "items": {"type": "integer"}}
    assert generate_schema(set[str]) == {
        "type": "array",
        "items": {"type": "string"},
        "uniqueItems": True,
    }
    assert generate_schema(dict[str, int]) == {
        "type": "object",
        "additionalProperties": {"type": "integer"},
    }
    assert generate_schema(tuple[int, str]) == {
        "type": "array",
        "prefixItems": [{"type": "integer"}, {"type": "string"}],
        "minItems": 2,
        "maxItems": 2,
    }


def test_optional_and_unions() -> None:
    schema = generate_schema(int | None)
    assert schema == {"anyOf": [{"type": "integer"}, {"type": "null"}]}
    schema = generate_schema(int | str)
    assert schema == {"anyOf": [{"type": "integer"}, {"type": "string"}]}


def test_nested_dataclasses_use_defs() -> None:
    schema = generate_schema(Person)
    assert "$defs" in schema
    person_def = schema["$defs"]["Person"]
    assert person_def["properties"]["name"] == {"type": "string"}
    assert person_def["properties"]["address"] == {"$ref": "#/$defs/Address"}
    assert set(person_def["required"]) == {"name", "age", "address"}
    # default values are included for determinism
    assert schema["$defs"]["Address"]["properties"]["zip_code"].get("default") == "00000"


def test_any_is_marked_permissive() -> None:
    schema = generate_schema(Any)
    assert schema == {"x-ghemud_agentkit-any": True}


@pytest.mark.parametrize(
    "annotation",
    [
        callable,
        complex,
    ],
)
def test_unsupported_types_fail_closed(annotation: type) -> None:
    with pytest.raises(UnsupportedTypingError):
        generate_schema(annotation)


def test_variadic_parameters_rejected() -> None:
    def bad(*args: int) -> int:  # pragma: no cover - never called
        return 0

    with pytest.raises(UnsupportedTypingError, match="variadic"):
        schema_for_callable(bad)


def test_untyped_parameter_rejected() -> None:
    def bad(x) -> int:  # pragma: no cover - never called
        return x

    with pytest.raises(UnsupportedTypingError, match="no type annotation"):
        schema_for_callable(bad)


def test_callable_schema_defaults_and_required() -> None:
    def sample(a: int, b: str = "x", c: list[int] | None = None) -> str:  # pragma: no cover
        return b

    schema = schema_for_callable(sample)
    assert schema["type"] == "object"
    assert schema["required"] == ["a"]
    assert schema["properties"]["b"]["default"] == "x"
    assert schema["additionalProperties"] is False


def test_deterministic_serialization() -> None:
    once = canonical_schema_json(generate_schema(Person))
    twice = canonical_schema_json(generate_schema(Person))
    assert once == twice


def test_schema_generator_version_pinned() -> None:
    assert isinstance(SCHEMA_GENERATOR_VERSION, int)
    assert SCHEMA_GENERATOR_VERSION >= 1


def test_annotated_metadata_applied() -> None:
    def sample(q: Annotated[int, {"minimum": 1, "maximum": 10}] = 5) -> int:  # pragma: no cover
        return q

    schema = schema_for_callable(sample)
    prop = schema["properties"]["q"]
    assert prop["minimum"] == 1
    assert prop["maximum"] == 10
    assert prop["default"] == 5


def test_annotated_secret_marker_surfaces() -> None:
    def sample(api_key: Annotated[str, {"secret": True}]) -> str:  # pragma: no cover
        return api_key

    schema = schema_for_callable(sample)
    assert schema["properties"]["api_key"].get("secret") is True


def test_pydantic_models_supported_when_installed() -> None:
    pydantic = pytest.importorskip("pydantic")

    class Model(pydantic.BaseModel):
        name: str
        age: int = 0

    schema = generate_schema(Model)
    assert schema["x-ghemud_agentkit-source"] == "pydantic"
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {"name", "age"}
